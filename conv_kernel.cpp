#include <hls_stream.h>
#include <ap_int.h>

// HARDWARE BOUNDS
#define MAX_IMG_W 416 
#define MAX_IMG_H 416
#define CH 16 
#define FILTERS_PER_TILE 8  
#define K 3
#define CH_TILE 4

typedef ap_int<16> data_t;
typedef ap_int<32> acc_t;       
typedef ap_uint<256> vec_t;     

struct pixel_t{ data_t ch[CH]; };
struct conv_t{ data_t f[FILTERS_PER_TILE]; };

void load_weights_brick(vec_t *weights_flat, data_t weights[FILTERS_PER_TILE][CH][K][K], int f_base) {
#pragma HLS INLINE off
    int offset = (f_base * K * K); 
    for(int f=0; f<FILTERS_PER_TILE; f++) {
        for(int r=0; r<K; r++) {
            for(int c=0; c<K; c++) {
#pragma HLS PIPELINE II=1
                vec_t w_vec = weights_flat[offset + (f * K * K) + (r * K) + c];
                for(int ch=0; ch<CH; ch++) {
#pragma HLS UNROLL
                    weights[f][ch][r][c] = w_vec.range(ch*16+15, ch*16);
                }
            }
        }
    }
}

void load_image_brick(vec_t *image, hls::stream<pixel_t> &pix_stream, int img_height, int img_width) {
#pragma HLS INLINE off
    for(int r=0; r<img_height; r++) {
        for(int c=0; c<img_width; c++) {
#pragma HLS PIPELINE II=1
            vec_t v = image[r * img_width + c];
            pixel_t p;
            for(int ch=0; ch<CH; ch++) {
#pragma HLS UNROLL
                p.ch[ch] = v.range(ch*16+15, ch*16);
            }
            pix_stream.write(p);
        }
    }
}

void conv_engine(hls::stream<pixel_t> &pix_stream, hls::stream<conv_t> &conv_stream,
                 data_t weights[FILTERS_PER_TILE][CH][K][K], int img_height, int img_width) {
#pragma HLS INLINE off
    data_t linebuf1[CH][MAX_IMG_W];
    data_t linebuf2[CH][MAX_IMG_W];
    data_t window[CH][K][K];
    
#pragma HLS ARRAY_PARTITION variable=linebuf1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=linebuf2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=window complete dim=0
#pragma HLS BIND_STORAGE variable=linebuf1 impl=bram
#pragma HLS BIND_STORAGE variable=linebuf2 impl=bram

    acc_t sums[FILTERS_PER_TILE];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1

    for(int r=0; r<img_height; r++) {
        for(int c=0; c<img_width; c++) {
            for(int ch_t=0; ch_t < CH/CH_TILE; ch_t++) {
#pragma HLS PIPELINE II=1 
                if (ch_t == 0) {
                    pixel_t p = pix_stream.read();
                    for(int ch=0; ch<CH; ch++) {
#pragma HLS UNROLL
                        for(int i=0; i<3; i++) {
                            window[ch][i][0] = window[ch][i][1];
                            window[ch][i][1] = window[ch][i][2];
                        }
                        window[ch][0][2] = linebuf2[ch][c];
                        window[ch][1][2] = linebuf1[ch][c];
                        window[ch][2][2] = p.ch[ch];
                        linebuf2[ch][c] = linebuf1[ch][c];
                        linebuf1[ch][c] = p.ch[ch];
                    }
                }
                if (r >= 2 && c >= 2) {
                    conv_t out;
                    for(int f=0; f<FILTERS_PER_TILE; f++) {
#pragma HLS UNROLL
                        acc_t part_sum = 0;
                        for(int t=0; t<CH_TILE; t++) {
                            int ch = ch_t * CH_TILE + t;
                            part_sum += window[ch][0][0] * weights[f][ch][0][0] + window[ch][0][1] * weights[f][ch][0][1] + window[ch][0][2] * weights[f][ch][0][2] +
                                        window[ch][1][0] * weights[f][ch][1][0] + window[ch][1][1] * weights[f][ch][1][1] + window[ch][1][2] * weights[f][ch][1][2] +
                                        window[ch][2][0] * weights[f][ch][2][0] + window[ch][2][1] * weights[f][ch][2][1] + window[ch][2][2] * weights[f][ch][2][2];
                        }
                        // This causes the II=4 stall, but the math is functionally correct.
                        sums[f] = (ch_t == 0) ? part_sum : (acc_t)(sums[f] + part_sum);
                        if (ch_t == (CH/CH_TILE - 1)) {
                            out.f[f] = (sums[f] < 0) ? (data_t)0 : (data_t)sums[f];
                        }
                    }
                    if (ch_t == (CH/CH_TILE - 1)) conv_stream.write(out);
                }
            }
        }
    }
}

void relu_pool(hls::stream<conv_t> &conv_stream, hls::stream<conv_t> &pool_stream, int img_height, int img_width) {
#pragma HLS INLINE off
    data_t poolbuf[FILTERS_PER_TILE][2][MAX_IMG_W];
    
#pragma HLS ARRAY_PARTITION variable=poolbuf complete dim=1
#pragma HLS ARRAY_PARTITION variable=poolbuf complete dim=2
#pragma HLS BIND_STORAGE variable=poolbuf impl=bram

    for(int r=0; r < (img_height-2); r++) {
        for(int c=0; c < (img_width-2); c++) {
#pragma HLS PIPELINE II=1
            conv_t in = conv_stream.read();
            conv_t out;
            for(int f=0; f<FILTERS_PER_TILE; f++) {
#pragma HLS UNROLL
                poolbuf[f][r%2][c] = in.f[f];
                if(r >= 1 && c >= 1 && r%2 == 1 && c%2 == 1) {
                    data_t m1 = (poolbuf[f][0][c-1] > poolbuf[f][0][c]) ? poolbuf[f][0][c-1] : poolbuf[f][0][c];
                    data_t m2 = (poolbuf[f][1][c-1] > poolbuf[f][1][c]) ? poolbuf[f][1][c-1] : poolbuf[f][1][c];
                    out.f[f] = (m1 > m2) ? m1 : m2;
                }
            }
            if(r >= 1 && c >= 1 && r%2 == 1 && c%2 == 1) pool_stream.write(out);
        }
    }
}

void store_output_brick(vec_t *output, hls::stream<conv_t> &pool_stream, int f_base, int img_height, int img_width) {
#pragma HLS INLINE off
    int pool_h = (img_height - 2) / 2;
    int pool_w = (img_width - 2) / 2;
    
    // VERIFIED FIX: Safe offset calculation preventing integer truncation
    int tile_idx = f_base / FILTERS_PER_TILE;
    int offset   = tile_idx * pool_h * pool_w;
    
    for(int i=0; i < (pool_h * pool_w); i++) {
#pragma HLS PIPELINE II=1
        conv_t p = pool_stream.read();
        vec_t packed = 0;
        for(int f=0; f<FILTERS_PER_TILE; f++) {
#pragma HLS UNROLL
            packed.range(f*16+15, f*16) = p.f[f];
        }
        output[offset + i] = packed;
    }
}

void compute_brick(vec_t *image, vec_t *output, data_t weights[FILTERS_PER_TILE][CH][K][K], int f_base, int img_height, int img_width) {
#pragma HLS DATAFLOW
    hls::stream<pixel_t> pix_stream;
    hls::stream<conv_t> conv_stream;
    hls::stream<conv_t> pool_stream;
    
#pragma HLS STREAM variable=pix_stream depth=4
#pragma HLS STREAM variable=conv_stream depth=4
#pragma HLS STREAM variable=pool_stream depth=4
#pragma HLS BIND_STORAGE variable=pix_stream impl=srl
#pragma HLS BIND_STORAGE variable=conv_stream impl=srl
#pragma HLS BIND_STORAGE variable=pool_stream impl=srl

    load_image_brick(image, pix_stream, img_height, img_width);
    conv_engine(pix_stream, conv_stream, weights, img_height, img_width);
    relu_pool(conv_stream, pool_stream, img_height, img_width);
    store_output_brick(output, pool_stream, f_base, img_height, img_width);
}

extern "C" void cnn_accel(vec_t *image, vec_t *weights_flat, vec_t *output, int total_filters, int img_height, int img_width) {
#pragma HLS INTERFACE m_axi port=image bundle=gmem0 depth=256
#pragma HLS INTERFACE m_axi port=weights_flat bundle=gmem1 depth=288
#pragma HLS INTERFACE m_axi port=output bundle=gmem2 depth=98

#pragma HLS INTERFACE s_axilite port=image
#pragma HLS INTERFACE s_axilite port=weights_flat
#pragma HLS INTERFACE s_axilite port=output
#pragma HLS INTERFACE s_axilite port=total_filters
#pragma HLS INTERFACE s_axilite port=img_height
#pragma HLS INTERFACE s_axilite port=img_width
#pragma HLS INTERFACE s_axilite port=return

    data_t local_weights[FILTERS_PER_TILE][CH][K][K];
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=1
#pragma HLS ARRAY_PARTITION variable=local_weights cyclic factor=4 dim=2
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=3
#pragma HLS ARRAY_PARTITION variable=local_weights complete dim=4

    for (int f_base = 0; f_base < total_filters; f_base += FILTERS_PER_TILE) {
        load_weights_brick(weights_flat, local_weights, f_base);
        compute_brick(image, output, local_weights, f_base, img_height, img_width);
    }
}