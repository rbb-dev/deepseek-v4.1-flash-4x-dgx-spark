// A stand-in for libnvidia-ml.so.1: counts how often it is opened and closed, and refuses on request (node_stats_test).
namespace {
int opened = 0, closed = 0, no_init = 0, no_handle = 0;
}
extern "C" {
int stub_opened() { return opened; }
int stub_closed() { return closed; }
void stub_refuse(int init, int handle) { no_init = init, no_handle = handle; }
int nvmlInit_v2() { return no_init > 0 ? no_init--, 9 : (++opened, 0); }
int nvmlShutdown() { return ++closed, 0; }
int nvmlDeviceGetHandleByIndex_v2(unsigned, void** d) { return no_handle > 0 ? no_handle--, 9 : (*d = &opened, 0); }
int nvmlDeviceGetTemperature(void*, int, unsigned* v) { return opened > closed ? (*v = 61, 0) : 1; }
int nvmlDeviceGetUtilizationRates(void*, unsigned* v) { return opened > closed ? (v[0] = 97, v[1] = 40, 0) : 1; }
int nvmlDeviceGetClockInfo(void*, int, unsigned* v) { return opened > closed ? (*v = 2190, 0) : 1; }
int nvmlDeviceGetMaxClockInfo(void*, int, unsigned* v) { return opened > closed ? (*v = 3003, 0) : 1; }
int nvmlDeviceGetPowerUsage(void*, unsigned* v) { return opened > closed ? (*v = 48500, 0) : 1; }
int nvmlDeviceGetCurrentClocksEventReasons(void*, unsigned long long* v) { return opened > closed ? (*v = 4, 0) : 1; }
}
