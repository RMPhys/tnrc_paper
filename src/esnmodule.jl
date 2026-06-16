"""
    ESNmodule

Author: Rodrigo Martínez-Peña, rodrigo.martinez@dipc.org 
This module contains all the functions about the ESN method that
we will employ in the main. 
"""
module ESNmodule
include("packgs.jl")
using Distributions # For the uniform distribution
using Random # For rand() with seed
abstract type ESNModel end

"""
    build_ρW(Nr::Int64,ρ::Float64)
Function to build the reservoir matrix W.

# Arguments:

- `Nr::Int64`: Number of reservoir nodes.
- `ρ::Float64`: Spectral radius of the reservoir matrix.

# Returns:

- `ρW::Matrix{Float64}`: Reservoir matrix.
"""
function build_ρW(Nr::Int64,ρ::Float64)
    Random.seed!(42) # setting the random seed
    W = rand(Uniform(-1.0,1.0),Nr,Nr)
    λmax = maximum(abs.(eigvals(W)))
    ρW = W/λmax #normalize by the spectral radius of W
    ρW = ρ*ρW # scale with the desired spectral radius
    return ρW
end


#########################ESNVanilla################################
"""
    ESNVanilla <: ESNModel
ESNVanilla(Nr::Int64,ρ::Float64,g::Float64,p::Int64)
Constructor for the simplest ESN model.

# Arguments:

- `Nr::Int64`: Number of reservoir nodes.
- `W::Matrix{Float64}`: reservoir matrix.
- `ρ::Float64`: Reservoir connectivity.
- `g::Float64`: Input connectivity.
- `λ::Float64`: Regularization hyperparameter.
- `p::Int64`: Input dimension.

# Returns:

- `ESNVanilla`: An instance of the ESNVanilla model.
"""
struct ESNVanilla <: ESNModel 
    ρW :: Matrix{Float64}
    gv :: Matrix{Float64}
    λ :: Float64
    Nr :: Int64
    name :: String
    function ESNVanilla(ρ::Float64,λ::Float64,Nr::Int64,g::Float64,p::Int64)
        Random.seed!(42) # setting the random seed
        gv = rand(Uniform(-g,g),Nr,p)
        ρW = build_ρW(Nr,ρ)
        return new(ρW,gv,λ,Nr,"ESNVanilla")
    end
end   

function dynamics(model::ESNVanilla,xin::Vector{Float64},uin::Vector{Float64})
    return tanh.(model.ρW * xin .+ model.gv * uin)
end 

###############################################################################

"""
    washout_phase(model::ESNModel,u::Matrix{Float64},washout::Int64)
Function to perform the washing out phase or resynchronize the reservoir.
# Arguments:
- `model::ESNModel`: ESN model.
- `u::Matrix{Float64}`: Input matrix.
- `washout::Int64`: Number of washout steps.
# Returns:
- `x0::Vector{Float64}`: Reservoir state after the washing out phase.
"""
function washout_phase(model::ESNModel,u::Matrix{Float64},washout::Int64)
    x0 = zeros(Float64,model.Nr)
    # Washing out phase
    for t=1:washout
        x0  = dynamics(model,x0,u[t,:])
    end
    return x0
end

"""
    RES_construct(model::ESNModel,u::Matrix{Float64},x0::Vector{Float64},N::Int64)
Function to construct the reservoir state-space matrix.
# Arguments:
- `model::ESNModel`: ESN model.
- `u::Matrix{Float64}`: Input matrix.
- `x0::Vector{Float64}`: Initial reservoir state.
- `N::Int64`: Number of steps.
# Returns:
- `RES::Matrix{Float64}`: Reservoir state-space matrix.
"""
function RES_construct(model::ESNModel,u::Matrix{Float64},x0::Vector{Float64},N::Int64)
    RES = Matrix{Float64}(undef,N,model.Nr)
    RES[1,:] = dynamics(model,x0,u[1,:])
    # Training phase
    for t=2:N
        RES[t,:] = dynamics(model,RES[t-1,:],u[t,:])
    end 
    return RES
end

"""
    pred_closedloop(model::ESNModel,u1::Vector{Float64},weights::Matrix{Float64},x0::Vector{Float64},Ntest::Int64)
Function to autonomously predict the output of the ESN model in a closed-loop scheme, i.e., the output is fed back as input.
# Arguments:
- `model::ESNModel`: ESN model.
- `u1::Vector{Float64}`: Initial input.
- `weights::Matrix{Float64}`: Regression weights.
- `x0::Vector{Float64}`: Initial reservoir state.
- `Ntest::Int64`: Number of steps.
# Returns:
- `yhat::Matrix{Float64}`: Predicted output.
"""
function pred_closedloop(model::ESNModel,u1::Vector{Float64},weights::Matrix{Float64},x0::Vector{Float64},Ntest::Int64)   
    l = size(weights,2)
    yhat = Matrix{Float64}(undef,Ntest,l)
    x = 1*x0
    u = 1*u1
    for t=1:Ntest
        x  = dynamics(model,x,u)
        yhat[t,:] = transpose(weights[1:end-1,:])*x .+ weights[end,:]
        u = yhat[t,:]
    end
    return yhat
end

"""
    train(model::ESNModel,u::Matrix{Float64},y::Matrix{Float64},N::Int64,washout::Int64)
Function to train the ESN model.
# Arguments:
- `model::ESNModel`: ESN model.
- `u::Matrix{Float64}`: Input matrix.
- `y::Matrix{Float64}`: Target matrix.
- `N::Int64`: Number of steps.
- `washout::Int64`: Number of washout steps.
# Returns:
- `weights::Matrix{Float64}`: Regression weights.
- `RES::Matrix{Float64}`: Reservoir state-space matrix.
"""
function train(model::ESNModel,u::Matrix{Float64},y::Matrix{Float64},N::Int64,washout::Int64)
    # Washing out phase
    x0 = washout_phase(model,u[1:washout,:],washout)
    # Training phase
    RES = RES_construct(model,u[washout+1:N,:],x0,N-washout)
    weights = regression(RES,y[washout+1:N,:],model.λ) 
    return weights,RES[end,:]
end

"""
    pred_openloop(model::ESNModel,u::Matrix{Float64},weights::Matrix{Float64},x0::Vector{Float64},Ntest::Int64)
Function to predict the output of the ESN model in an open-loop scheme, i.e., the output is not fed back as input.
# Arguments:
- `model::ESNModel`: ESN model.
- `u::Matrix{Float64}`: Input matrix.
- `weights::Matrix{Float64}`: Regression weights.
- `x0::Vector{Float64}`: Initial reservoir state.
- `Ntest::Int64`: Number of steps.
# Returns:
- `yhat::Matrix{Float64}`: Predicted output.
"""
function pred_openloop(model::ESNModel,u::Matrix{Float64},weights::Matrix{Float64},x0::Vector{Float64},Ntest::Int64) 
    RES = RES_construct(model,u,x0,Ntest)
    RESplusone = hcat(RES,ones(Float64,size(RES, 1)))
    yhat=RESplusone*weights  
    return yhat 
end

"""
        regression(A::Matrix{Float64},y::Matrix{Float64},λ::Float64)
Function to perform ridge regression.
# Arguments:
- `A::Matrix{Float64}`: Design matrix.
- `y::Matrix{Float64}`: Target matrix.
- `λ::Float64`: Regularization hyperparameter.
# Returns:
- `weights::Matrix{Float64}`: Regression weights.
"""
function regression(A::Matrix{Float64},y::Matrix{Float64},λ::Float64) 
    ymean = mean(y,dims=1) 
    ycenter = y .- ymean #centered y
    Amean = mean(A,dims=1)
    Acenter = A .- Amean #centered A
    weights = (transpose(Acenter)*Acenter + λ*I)\(transpose(Acenter)*ycenter)
    intercept = ymean - Amean*weights
    return vcat(weights,intercept)
end



end #end of module
