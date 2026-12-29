#include <iostream>
#include <omp.h>

int main() {
    std::cout << "=== OpenMP Parallel Test ===" << std::endl;
    std::cout << "Max threads available: " << omp_get_max_threads() << std::endl;

    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        int total_threads = omp_get_num_threads();

        // critical ensures only one thread prints at a time so lines don't mix
        #pragma omp critical
        {
            std::cout << "Hello from OpenMP thread " << thread_id
                      << " of " << total_threads << std::endl;
        }
    }

    std::cout << "OpenMP test completed successfully." << std::endl;
    return 0;
}
