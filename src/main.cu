#include "application.cuh"
#include <exception>
#include <iostream>

int main()
{
    try
    {
        run();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
