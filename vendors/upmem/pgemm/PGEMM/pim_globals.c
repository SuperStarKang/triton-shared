#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#include <dpu.h>
#ifdef __cplusplus
}
#endif

// Defaults for optional JSON metadata symbols referenced by legacy tooling.
const char* g_json_log_path = NULL;
const char* g_binary_path = NULL;
int g_json_reps = 1;
int g_json_log_countdown = 0;
