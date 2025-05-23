"""
    Common

Author: Rodrigo Martínez-Peña, rodrigo.martinez@dipc.org 
This module contains all the functions that are common to the different TN modes. 
Mostly functions that act over matrices.
"""

module Common
include("packgs.jl")
using SpectralDistances # For the Wasserstein distance.
using Statistics # For the mean function.

abstract type Metric end

@kwdef struct Metric_sMAPE <: Metric
    name::String = "sMAPE"
end 

@kwdef struct Metric_NRMSE <: Metric
    name::String = "NRMSE"
end 

@kwdef struct Metric_Wass <: Metric
    name::String = "Wass"
end 


"""
    tkron(A,B)
Returns the Kronecker product of two input tensors A,B.
Modified from https://github.com/kbatseli/SymmetricVolterra
    # Arguments:
    A,B : multiway array, tensors of the same order.
"""
function tkron(A,B)   
    # C{i,j,k} = C{(i2,i1), (j2,j1), (k2, k1)} = B{i2,j2,k2} * A{i1,j1,k1}
    n1=size(A)
    n2=size(B)
    d1=length(n1)
    d2=length(n2)
    
    # append with ones if the dimensions are not the same (due to Matlab's
    # removal of trailing ones in the dimension)
    if d1 > d2
        nB=(n2...,ones(Int64,d1-d2)...)
        nA = n1
    elseif d2 > d1
        nA=(n1...,ones(Int64,d2-d1)...)
        nB = n2
    else
        nA=n1
        nB=n2
    end
    
    if isa(A,Number)
        c=A*B[:] 
    else
        c=kron(A[:],B[:]) 
    end 
    
    # now reshape the vector into the desired tensor
    permI=Int64[] 
    for i=1:max(d1,d2)
        push!(permI,i)
        push!(permI,i+max(d1,d2))
    end
    nt=(nB...,nA...) #concatenates tuples. the dots remove a parenthesis
    C=reshape(permutedims(reshape(c,nt),permI),nA.*nB)
    return C
end



"""
    mkron(vars...)
Returns a Kronecker product of multiple input tensors x1,x2,x3... Needs
at least 2 input arguments. Alternatively, one can provide one tensor x1 
and a scalar a to compute the repeated Kronecker product of x1 with itself.
Modified from https://github.com/kbatseli/SymmetricVolterra
    # Arguments:
    x1,2,3,.. :  multiway array, tensors of arbitrary size but same order.
    a       :   scalar, only used when given with 1 input argument.
"""
function mkron(vars...)
    
    nv=length(vars)
    if nv<2
        error("Need at least 2 input arguments.")
    end
    # check whether second argument is a scalar, if so, then repeatedly apply
    # kronecker product onto first argument

    if isa(vars[2],Number)
        nv=vars[2]
        y=vars[1]
        for i=2:nv
            y=tkron(y,vars[1])
        end    
    else
        y=vars[1]
        for i=2:nv
            y=tkron(y,vars[i])
        end
    end
    return y
end


"""
    makeU(u,M,d)
Generates the N x (pM+1)^d matrix U in the matrix equation Y=U*reshape(V,[l,p*M+1])' 
for the identification of a p-input-l-output Volterra system, where V
is the MIMO Volterra tensor and N=size(u,1) is the number of measured samples.
    # Arguments:
    u : matrix, u(:,k) contains the kth input series,
    M : scalar, memory length of the Volterra system,
    d : scalar, maximal degree of the truncated Volterra series. 	
"""
function makeU(u,M,d)
 
    N,p=size(u)
    I = p*M+1 
    U=zeros(N,I^d)
    u=[zeros(M-1,p);u]
    for i=M:N+M-1            
        temp=ones(1,I)
        for j=1:M
            temp[2+(j-1)*p:2+j*p-1]=u[i-j+1,:]                
        end   
        U[i-M+1,:]=mkron(temp,d)
    end
    return U
end

""" 
    dotkron(A,B) or dotkron(A,B,C)
Computes the row-wise right-Kronecker product of matrices A,B,C. Note
that this computes the right-Kronecker product such that the order of the
indices is maintained:
L=(L1  R=(R1   dotkron(L,R)=(R1⊗L1
   L2)    R2)                R2⊗L2)
output: r1 x c1.c2

    # Arguments:
    A,B,C : matrices.
"""
function dotkron(matrices...)

    nargin = length(matrices)
    if nargin==2
        L=matrices[1]     
        R=matrices[2]
        r1,c1=size(L)
        r2,c2=size(R)
        if r1 ≠ r2
            error("Matrices should have equal rows!")
        else
            return repeat(L,1,c2).*kron(R, ones(1, c1))  
        end
    elseif nargin==3
        L=matrices[1]     
        M=matrices[2]
        R=matrices[3]
        r1=size(L,1)
        r2=size(M,1)
        r3=size(R,1)
        if r1 ≠ r2 || r2 ≠r3  ||  r1≠r3
            error("Matrices should have equal rows!")
        else
            return dotkron(L, dotkron(M, R))
        end
    else
        error("Please input 2 or 3 matrices!")
    end    
end



"""
    y=khatr(A,B) or y=khatr(A,B,C)
Computes the column-wise right-Kronecker product of matrices A,B,C. Note
that this computes the right-Kronecker product such that the order of the
indices is maintained:
L=(L1, L2)  R=(R1, R2)   khatr(L,R)=(R1⊗L1,R2⊗L2)
output: r1 x c1.c2
# Arguments:
- A,B,C : matrices.
"""
function khatr(matrices...)

    nargin = length(matrices)
    if nargin==2
        L=matrices[1]     
        R=matrices[2]
        r1,c1=size(L)
        r2,c2=size(R)
        if c1 ≠ c2
            error("Matrices should have equal columns!")
        else
            return repeat(L,r2,1).*kron(R, ones(r1, 1))  
        end
    elseif nargin==3
        L=matrices[1]     
        M=matrices[2]
        R=matrices[3]
        c1=size(L,2)
        c2=size(M,2)
        c3=size(R,2)
        if c1 ≠ c2 || c2 ≠c3  ||  c1≠c3
            error("Matrices should have equal columns!")
        else
            return khatr(L, khatr(M, R))
        end
    else 
        error("Please input 2 or 3 matrices!")
    end
end


"""
    NRMSE(target,prediction,steps)
Computes a single value of the normalized root mean square error
for a window of time steps and for a given target and prediction. 
With accumulation of the error over time steps.

# Arguments
- `target`: target
- `prediction`: prediction
- `steps`: number of time steps
"""
function NRMSE(target,prediction,steps)
    σ2 = 0.0
    error = 0.0
    for i=1:steps
        error += norm(target[i,:]-prediction[i,:])^2
        σ2 += norm(target[i,:])^2
    end
    error = sqrt(error/σ2)
    return error
end

"""
    NRMSE_steps(target,prediction,steps)
Computes the error normalized root mean square error at different 
time steps for a given target and prediction. 
Without accumulation of the error over time steps.

# Arguments
- `target`: target
- `prediction`: prediction
- `steps`: number of time steps
"""
function NRMSE_steps(target,prediction,steps)
    error_list = Vector{Float64}(undef,steps)
    σ2_list = Vector{Float64}(undef,steps)
    for i=1:steps
        error_list[i] = norm(target[i,:]-prediction[i,:])^2
        σ2_list[i] = norm(target[i,:])^2
    end
    error_list .= sqrt.(error_list./σ2_list)
    return error_list
end

"""
    sMAPE(target,prediction,steps)
Computes the symmetric mean absolute percent error 
at different time steps for a given target and prediction. 
With accumulation of the error over time steps.

# Arguments
- `target`: target
- `prediction`: prediction
- `steps`: number of time steps
"""
function sMAPE(target,prediction,steps)
    error = 0.0
    for i=1:steps
        error += norm(target[i,:]-prediction[i,:])/(norm(target[i,:])+norm(prediction[i,:]))
    end 
    return 200 *error/steps
end

"""
    sMAPE_steps(target,prediction,steps)
Computes the symmetric mean absolute percent error 
at different time steps for a given target and prediction. 
With accumulation of the error over time steps.

# Arguments
- `target`: target
- `prediction`: prediction
- `steps`: number of time steps
"""
function sMAPE_steps(target,prediction,steps)
    error_list = Vector{Float64}(undef,steps)
    error = 0.0
    for i=1:steps
        error += norm(target[i,:]-prediction[i,:])/(norm(target[i,:])+norm(prediction[i,:]))
        error_list[i] = error/i
    end 
    return 200 .* error_list
end

"""
    compute_E_bar(u::Matrix{Float64},N::Int64)
Computes the average error between targets from the training and warming-up data set.
# Arguments
- `u`: matrix of the training and warming-up data set
- `N`: number of samples
# Returns
- `E_bar`: average error
"""
function compute_E_bar(u::Matrix{Float64},N::Int64)
    return mean([norm(u[j,:]-u[k,:]) for j=1:N for k=j+1:N])
end

"""
    compute_VPT(target,prediction,lyap_time,dt,E_bar,threshold=0.2)
Computes the value of the VPT (Value Prediction Time) for a given target and prediction.
# Arguments
- `target`: target
- `prediction`: prediction
- `lyap_exp`: Lyapunov exponent
- `dt`: time step
- `E_bar`: average error
- `threshold`: threshold for the error
# Returns
- value of the VPT
"""
function compute_VPT(target,prediction,lyap_exp,dt,E_bar,threshold=0.2)
    """From the 2024 paper of https://github.com/awikner/res-noise-stabilization"""
    error = 0.0
    step = 1
    while error < threshold && step < length(target[:,1])
        error = norm(target[step,:]-prediction[step,:])/E_bar
        step += 1
    end
    return (step-1)*dt*lyap_exp
end


"""
    metric_val(metric::Metric,target,prediction,steps)
Computes the value of a given metric for a target and prediction 
    accumulated for a given number of time steps.
# Arguments
- `metric`: metric
- `target`: target
- `prediction`: prediction
- `steps`: number of time steps
# Returns
- value of the metric
"""
function metric_val(metric::Metric_sMAPE,target,prediction,steps)
    error = 0.0
    for i=1:steps
        error += norm(target[i,:]-prediction[i,:])/(norm(target[i,:])+norm(prediction[i,:]))
    end 
    return 200 *error/steps
end

function metric_val(metric::Metric_NRMSE,target,prediction,steps)
    σ2 = 0.0
    error = 0.0
    for i=1:steps
        error += norm(target[i,:]-prediction[i,:])^2
        σ2 += norm(target[i,:])^2
    end
    error = sqrt(error/σ2)
    return error
end

function metric_val(metric::Metric_Wass,target,prediction,steps)
    dist = WelchOptimalTransportDistance(p=2)
    p = size(target,2)
    error = mean([dist(target[1:steps,j],prediction[1:steps,j]) for j=1:p])
    return error
end

end #end of module


