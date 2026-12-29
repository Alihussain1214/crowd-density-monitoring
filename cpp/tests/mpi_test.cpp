#include <iostream>
#include <mpi.h>

int main(int argc, char* argv[]) {
    // Initialize the MPI execution environment
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 0;

    // Get this process's rank (ID) and the total number of processes
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    std::cout << "Hello from MPI process rank " << rank
              << " of " << world_size << std::endl;
    std::cout.flush();

    // Finalize the MPI execution environment
    MPI_Finalize();
    return 0;
}
