/* Integer-only MLP inference. Model constants come from the generated model.h.
 * int8 activations/weights, int32 accumulators, int64 requantisation multiply. No float, no division, no libm. */
#include <stdint.h>
#include "model.h"

static int8_t buf_a[MAX_WIDTH], buf_b[MAX_WIDTH];

void mlp_logits(const int8_t *in, int32_t *out)
{
    const int8_t *src = in;
    int8_t *dst = buf_a;
    for (int l = 0; l < N_LAYERS; l++) {
        const int n_in = LAYER_IN[l], n_out = LAYER_OUT[l];
        const int8_t *W = LAYER_W[l];
        for (int j = 0; j < n_out; j++) {
            int32_t acc = LAYER_B[l][j];
            for (int i = 0; i < n_in; i++) acc += (int32_t)W[i * n_out + j] * src[i];
            if (l == N_LAYERS - 1) {
                out[j] = acc;
            } else {
                if (acc < 0) acc = 0;
                int64_t v = ((int64_t)acc * LAYER_M0[l] + ((int64_t)1 << (LAYER_SHIFT[l] - 1))) >> LAYER_SHIFT[l];
                dst[j] = (int8_t)(v > ACT_MAX ? ACT_MAX : v);
            }
        }
        src = dst;
        dst = (dst == buf_a) ? buf_b : buf_a;
    }
}

int mlp_predict(const int8_t *in)
{
    int32_t o[N_CLASSES];
    mlp_logits(in, o);
    int best = 0;
    for (int k = 1; k < N_CLASSES; k++) if (o[k] > o[best]) best = k;
    return best;
}
