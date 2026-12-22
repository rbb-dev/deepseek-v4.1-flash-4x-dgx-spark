//! A request body that must keep arriving. Every route takes its body whole before (or while) it works, and nothing in the HTTP stack
//! gives a body a deadline of its own, so a client that sends part of a declared body and then nothing would hold the request, and what
//! it has read, until its connection closed. The same two rules as an image upload's: a body that sends nothing for `idle` ends the
//! request, and so does one that comes slower than `min_rate` bytes a second over each `idle`.

use axum::body::{Body, Bytes};
use http_body::Frame;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

/// The error text of a body that stopped arriving: the routes answer 408 for a body error that starts with it.
pub const BODY_STALLED: &str = "the request body stopped arriving";
/// The error text of a body that came too slowly.
pub const BODY_SLOW: &str = "the request body came too slowly";

/// A consumer's time between frames shorter than this is not counted as away (it is the time to take a frame).
const AWAY: Duration = Duration::from_millis(50);

/// `inner` with its idle and rate bounds. Only the time the consumer spends waiting on the body counts: a consumer that stops polling
/// (a request waiting for its image lease to be granted while the client's bytes sit in the socket) is not the client's silence.
pub struct Timed {
    inner: Body,
    idle: Duration,
    min_rate: u64,
    /// fires when the body has been pending for `idle`; armed by the first pending poll after a frame, cleared by the next frame
    wait: Pin<Box<tokio::time::Sleep>>,
    armed: bool,
    /// when the consumer last got a frame or a pending answer back from this body
    last_poll: Instant,
    /// when the current rate measure began, and the bytes that had come then
    window: (Instant, u64),
    seen: u64,
}

impl Timed {
    pub fn new(inner: Body, idle: Duration, min_rate: u64) -> Timed {
        Timed { inner, idle, min_rate, wait: Box::pin(tokio::time::sleep(idle)), armed: false, last_poll: Instant::now(), window: (Instant::now(), 0), seen: 0 }
    }
}

impl http_body::Body for Timed {
    type Data = Bytes;
    type Error = axum::BoxError;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, axum::BoxError>>> {
        let this = self.get_mut();
        // time the consumer spent away since the last frame (it was not waiting on the body: a lease ask, its own work) is not the
        // client's: the rate window starts that much later. A body that was left pending (`armed`) was being waited on, so its time is the
        // client's; a consumer that polls, gets Pending and then goes away for good is not told apart from one that waits (no caller does
        // it: the lease loop awaits each frame to the end).
        if !this.armed {
            let away = this.last_poll.elapsed();
            if away >= AWAY {
                this.window.0 += away;
            }
        }
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                this.armed = false;
                this.last_poll = Instant::now();
                if let Some(d) = frame.data_ref() {
                    this.seen += d.len() as u64;
                }
                let (t0, at) = this.window;
                let took = t0.elapsed();
                if this.min_rate > 0 && took >= this.idle {
                    if ((this.seen - at) as f64) < this.min_rate as f64 * took.as_secs_f64() {
                        let msg = format!("{BODY_SLOW}: {} bytes in {:.0} s, under {} KiB/s", this.seen - at, took.as_secs_f64(), this.min_rate >> 10);
                        return Poll::Ready(Some(Err(msg.into())));
                    }
                    this.window = (Instant::now(), this.seen);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(e.into()))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => {
                if !this.armed {
                    // the wait begins now, not when the request was built or the last frame came
                    this.armed = true;
                    this.wait.as_mut().reset(tokio::time::Instant::now() + this.idle);
                }
                this.last_poll = Instant::now();
                if this.wait.as_mut().poll(cx).is_ready() {
                    Poll::Ready(Some(Err(format!("{BODY_STALLED} for {} s", this.idle.as_secs()).into())))
                } else {
                    Poll::Pending
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

/// The bounds on every request's body (a middleware of the whole router).
pub async fn bounded(
    axum::extract::State(app): axum::extract::State<std::sync::Arc<crate::server::App>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let (parts, body) = req.into_parts();
    let body = Body::new(Timed::new(body, app.cfg.body_idle, app.cfg.body_min_rate));
    next.run(axum::extract::Request::from_parts(parts, body)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn next(t: &mut Timed) -> Option<Result<Frame<Bytes>, axum::BoxError>> {
        std::future::poll_fn(|cx| http_body::Body::poll_frame(Pin::new(&mut *t), cx)).await
    }

    /// The rate measure leaves out the consumer's own time: a consumer that takes a byte, works for 0.7 s, and comes back (three times, a
    /// bit over the 1 s bound in all) has not been served slowly by the client, though three bytes is far under the minimum rate.
    #[tokio::test]
    async fn a_consumer_that_is_away_between_frames_is_not_told_the_body_is_slow() {
        let chunks = tokio_stream::iter(std::iter::repeat_with(|| Ok::<_, std::convert::Infallible>(Bytes::from_static(b"a"))));
        let mut t = Timed::new(Body::from_stream(chunks), Duration::from_secs(1), 1000);
        for _ in 0..3 {
            let f = next(&mut t).await.expect("a frame").expect("not ended as slow or stalled");
            assert_eq!(f.data_ref().map(|d| d.len()), Some(1));
            tokio::time::sleep(Duration::from_millis(700)).await;
        }
    }
}
