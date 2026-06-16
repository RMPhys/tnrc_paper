# Set the number of BLAS (MKL) threads
""" CAREFUL! changing the number of threads changes 
    the random seed. 
"""
ENV["MKL_NUM_THREADS"] = "1"  
using MKL #It speeds up the code a bit
using LinearAlgebra

