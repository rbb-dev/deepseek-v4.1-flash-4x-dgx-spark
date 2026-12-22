//! The accept loop. It is axum's own (a connection a task, graceful shutdown that waits for the connections to finish) with one
//! difference: hyper is given a timer. axum's `serve` builds hyper's connection without one, and hyper then silently skips its header read
//! timeout, so a client that sends half a request head and nothing more would hold its connection (and a place under the connection cap)
//! until it closed it. Here a head that is not whole within `header_read` closes the connection.
//!
//! Errors of the socket's accept (running out of open files among them) are waited out a second at a time inside the listener
//! (axum's `Listener` for `TcpListener`), and the connection cap of `linger::LingerListener` keeps the process from reaching its file
//! limit with client connections.

use crate::linger::{LingerListener, Peer};
use axum::extract::connect_info::ConnectInfo;
use axum::serve::Listener;
use hyper::service::Service as _;
use hyper::body::Incoming;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder;
use hyper_util::service::TowerToHyperService;
use std::future::Future;
use std::io;
use std::time::Duration;
use tokio::sync::watch;

/// The shared router as one connection's service: the same service for every connection, with the peer's address put into each request
/// for the handlers that ask for it (`ConnectInfo<Peer>`). Making it costs one clone of the router's handle, whatever the routes.
struct WithPeer {
    inner: TowerToHyperService<axum::Router>,
    peer: Peer,
}

impl hyper::service::Service<axum::http::Request<Incoming>> for WithPeer {
    type Response = <TowerToHyperService<axum::Router> as hyper::service::Service<axum::http::Request<Incoming>>>::Response;
    type Error = <TowerToHyperService<axum::Router> as hyper::service::Service<axum::http::Request<Incoming>>>::Error;
    type Future = <TowerToHyperService<axum::Router> as hyper::service::Service<axum::http::Request<Incoming>>>::Future;

    fn call(&self, mut req: axum::http::Request<Incoming>) -> Self::Future {
        req.extensions_mut().insert(ConnectInfo(self.peer));
        self.inner.call(req)
    }
}

/// Serve `routes` on `listener` until `shutdown` completes; then stop accepting and wait for the connections to end.
pub async fn serve(mut listener: LingerListener, routes: axum::Router, header_read: Duration, shutdown: impl Future<Output = ()> + Send + 'static) -> io::Result<()> {
    let (signal_tx, signal_rx) = watch::channel(());
    tokio::spawn(async move {
        shutdown.await;
        drop(signal_rx);
    });
    let (close_tx, close_rx) = watch::channel(());
    loop {
        let (io, addr) = tokio::select! {
            conn = listener.accept() => conn,
            _ = signal_tx.closed() => break,
        };
        let service = WithPeer { inner: TowerToHyperService::new(routes.clone()), peer: Peer(addr) };
        let (signal_tx, close_rx) = (signal_tx.clone(), close_rx.clone());
        tokio::spawn(async move {
            // this server speaks HTTP/1 only: without saying so hyper first reads the bytes that could start an HTTP/2 preface, with no timer
            let mut builder = Builder::new(TokioExecutor::new()).http1_only();
            builder.http1().timer(TokioTimer::new()).header_read_timeout(header_read);
            let mut conn = std::pin::pin!(builder.serve_connection(TokioIo::new(io), service));
            let mut closed = std::pin::pin!(signal_tx.closed());
            let mut shutting_down = false;
            loop {
                tokio::select! {
                    // a connection's own end (the client gone, a head not finished in time) is not worth a log line each
                    _ = conn.as_mut() => break,
                    _ = &mut closed, if !shutting_down => {
                        shutting_down = true;
                        conn.as_mut().graceful_shutdown();
                    }
                }
            }
            drop(close_rx);
        });
    }
    drop(close_rx);
    drop(listener);
    close_tx.closed().await;
    Ok(())
}
