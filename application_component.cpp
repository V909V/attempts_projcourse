#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cstring>
#include <stdexcept>

// XRT 2022 Compatible Headers (Experimental API)
#include "experimental/xrt_bo.h"
#include "experimental/xrt_device.h"
#include "experimental/xrt_kernel.h"

#ifndef ERT_CMD_STATE_COMPLETED
#define ERT_CMD_STATE_COMPLETED 4
#endif

void load_file_to_buffer(const std::string& filename, short* buffer, size_t expected_bytes) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);
    
    size_t actual_bytes = static_cast<size_t>(file.tellg());
    if (actual_bytes != expected_bytes) {
        throw std::runtime_error("Size mismatch in " + filename + 
                                 ". Expected: " + std::to_string(expected_bytes) + 
                                 ", Got: " + std::to_string(actual_bytes));
    }
    
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(buffer), expected_bytes);
    std::cout << "[INFO] Successfully loaded " << filename << std::endl;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <xclbin> <image.bin> <weights.bin>" << std::endl;
        return EXIT_FAILURE;
    }

    std::string xclbinFilename = argv[1];
    std::string imageFilename = argv[2];
    std::string weightsFilename = argv[3];

    try {
        std::cout << "[INFO] Initializing device and loading xclbin..." << std::endl;
        auto device = xrt::device(0);
        auto uuid = device.load_xclbin(xclbinFilename);
        
        xrt::kernel cnn_kernel;
        try {
            cnn_kernel = xrt::kernel(device, uuid, "cnn_accel");
        } catch (const std::exception& e) {
            throw std::runtime_error("Kernel 'cnn_accel' bind failed. Check HLS Top Name. XRT says: " + std::string(e.what()));
        }

        // Hardware Dimensions
        int img_h = 416, img_w = 416, channels = 16, total_filters = 32;
        int pool_h = img_h / 2, pool_w = img_w / 2;

        size_t image_size_bytes   = img_h * img_w * channels * sizeof(short);
        size_t weights_size_bytes = total_filters * channels * 3 * 3 * sizeof(short);
        
        // FIX APPLIED: Multiply by 2 to account for the 128-bit zero-padding in the 256-bit vectors
        size_t output_size_bytes  = pool_h * pool_w * total_filters * sizeof(short) * 2;

        std::cout << "[MEM] Image Bank ID:   " << cnn_kernel.group_id(0) << std::endl;
        std::cout << "[MEM] Weights Bank ID: " << cnn_kernel.group_id(1) << std::endl;
        std::cout << "[MEM] Output Bank ID:  " << cnn_kernel.group_id(2) << std::endl;

        auto bo_image   = xrt::bo(device, image_size_bytes, cnn_kernel.group_id(0));
        auto bo_weights = xrt::bo(device, weights_size_bytes, cnn_kernel.group_id(1));
        auto bo_output  = xrt::bo(device, output_size_bytes, cnn_kernel.group_id(2));

        auto ptr_image   = bo_image.map<short*>();
        auto ptr_weights = bo_weights.map<short*>();
        auto ptr_output  = bo_output.map<short*>();

        if (!ptr_image || !ptr_weights || !ptr_output) throw std::runtime_error("BO Mapping failed.");
        std::memset(ptr_output, 0, output_size_bytes);

        load_file_to_buffer(imageFilename, ptr_image, image_size_bytes);
        load_file_to_buffer(weightsFilename, ptr_weights, weights_size_bytes);

        std::cout << "[DEBUG] First 8 input image values: ";
        for (int i = 0; i < 8; i++) std::cout << ptr_image[i] << " ";
        std::cout << std::endl;

        std::cout << "[INFO] Syncing to FPGA..." << std::endl;
        bo_image.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        bo_weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        std::cout << "[INFO] Executing Kernel (2022 API Mode)..." << std::endl;
        auto start_time = std::chrono::high_resolution_clock::now();
        
        // 2022 Compatible Execution Model
        xrt::run run(cnn_kernel);
        run.set_arg(0, bo_image);
        run.set_arg(1, bo_weights);
        run.set_arg(2, bo_output);
        
        // FIX APPLIED: Restored the 3 scalar arguments required by the HLS kernel
        run.set_arg(3, total_filters);
        run.set_arg(4, img_h);
        run.set_arg(5, img_w);
        
        run.start();
        run.wait(); // Blocking wait for 2022 compatibility
        
        auto end_time = std::chrono::high_resolution_clock::now();

        // Checking state manually after the wait returns
        if (run.state() != ERT_CMD_STATE_COMPLETED) {
            throw std::runtime_error("Kernel failed. State: " + std::to_string(run.state()));
        }

        std::chrono::duration<double> hw_duration = end_time - start_time;
        std::cout << "[SUCCESS] FPGA took " << hw_duration.count() << " seconds." << std::endl;

        bo_output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        // Sanity check
        bool all_zero = true;
        std::cout << "[DEBUG] First 8 results: ";
        for (int i = 0; i < 8; i++) {
            std::cout << ptr_output[i] << " ";
            if (ptr_output[i] != 0) all_zero = false;
        }
        std::cout << std::endl;

        if (all_zero) std::cerr << "[WARN] Output is ALL ZEROS. Check AXI port/bank mappings." << std::endl;

        std::ofstream out_file("output.bin", std::ios::binary);
        if (out_file) {
            out_file.write(reinterpret_cast<const char*>(ptr_output), output_size_bytes);
            std::cout << "[INFO] Results saved to output.bin" << std::endl;
        } else {
            std::cerr << "[WARN] Could not write output.bin. Check permissions." << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "\n[FATAL] " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}