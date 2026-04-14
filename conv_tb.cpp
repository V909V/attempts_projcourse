#include <iostream>
#include <ap_int.h>

#define CH 16
#define K 3
#define FILTERS_PER_TILE 8   // Matches our new optimized kernel

// Test dynamically with our baseline values
#define TEST_FILTERS 32
#define TEST_HEIGHT 16
#define TEST_WIDTH 16
#define TEST_POOL_W ((TEST_WIDTH-K+1)/2)

typedef ap_int<16> data_t;
typedef ap_uint<256> vec_t; 

extern "C" void cnn_accel(vec_t *image, vec_t *weights_flat, vec_t *output, 
                          int total_filters, int img_height, int img_width);

int main() 
{
    int total_pixels = TEST_HEIGHT * TEST_WIDTH;
    
    vec_t *image = new vec_t[total_pixels]; 
    // FIX: Exact size for weights is Total Filters * 3 * 3
    vec_t *weights_flat = new vec_t[TEST_FILTERS * K * K]; 
    // FIX: Output size based on FILTERS_PER_TILE = 8
    vec_t *output = new vec_t[(TEST_FILTERS / FILTERS_PER_TILE) * (TEST_POOL_W * TEST_POOL_W)];

    std::cout << "Initializing parameterized spatial testbench..." << std::endl;

    for(int i=0; i<total_pixels; i++) {
        vec_t val = 0;
        for(int ch=0; ch<CH; ch++) {
            data_t pixel_val = (i + ch) % 5; 
            val.range(ch*16+15, ch*16) = pixel_val;
        }
        image[i] = val;
    }

    for(int f=0; f<TEST_FILTERS; f++) {
        for(int r=0; r<K; r++) {
            for(int c=0; c<K; c++) {
                vec_t val = 0;
                int idx = (f * K * K) + (r * K) + c;
                for(int ch=0; ch<CH; ch++) {
                    // Just putting a '1' in the center of a specific channel for debugging
                    data_t w_val = ((f%16) == ch && r == 1 && c == 1) ? 1 : 0; 
                    val.range(ch*16+15, ch*16) = w_val;
                }
                weights_flat[idx] = val;
            }
        }
    }

    std::cout << "Starting C-Sim (Filters: " << TEST_FILTERS << ", WxH: " << TEST_WIDTH << "x" << TEST_HEIGHT << ")..." << std::endl;
    
    cnn_accel(image, weights_flat, output, TEST_FILTERS, TEST_HEIGHT, TEST_WIDTH);

    std::cout << "Simulation Complete. Sample outputs:" << std::endl;

    // FIX: Print loops updated to iterate over 8-filter tiles
    for(int tile=0; tile<(TEST_FILTERS/FILTERS_PER_TILE); tile++) {
        std::cout << "--- TILE " << tile << " (Filters " << tile*FILTERS_PER_TILE << " to " << (tile*FILTERS_PER_TILE)+7 << ") ---" << std::endl;
        int offset = tile * (TEST_POOL_W * TEST_POOL_W);
        for(int r=0; r<TEST_POOL_W; r++) {
            for(int c=0; c<TEST_POOL_W; c++) {
                vec_t packed = output[offset + (r*TEST_POOL_W + c)];
                data_t f0_val = packed.range(15, 0);       
                data_t f1_val = packed.range(31, 16);      
                
                if (c == 0) std::cout << "Row " << r << ": ";
                std::cout << "[" << f0_val << ", " << f1_val << "] ";
            }
            std::cout << std::endl;
        }
    }

    delete[] image;
    delete[] weights_flat;
    delete[] output;

    std::cout << "\nTestbench finished successfully." << std::endl;
    return 0;
}