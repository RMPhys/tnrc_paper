"""
    TNmodule

Author: Rodrigo Martínez-Peña, rodrigo.martinez@dipc.org 
This module contains all the functions about TN methods. 
Some of the utils are called from the common.jl 
module just to separate what is intrinsecally
related to TN from functions that act over matrices.
"""
module TNmodule
include("packgs.jl")
include("common.jl")
import .Common
using Combinatorics # For the permutedims function

abstract type TNModel end
abstract type TNALS  <: TNModel end
abstract type TNPSEUDO  <: TNModel end
"""
    Pseudo21 <: TNPSEUDO
Struct asociated to the pseudoinverse method of Batselier's paper:
"Enforcing symmetry in tensor network MIMO Volterra identification",
IFAC PapersOnLine 54-7 (2021) 469–474.
"""
@kwdef struct Pseudo21 <: TNPSEUDO 
    name::String = "Pseudo21"
end 

"""
    Pseudo23 <: TNPSEUDO
Struct asociated to the pseudoinverse method of Batselier's paper:
"A Khatri-Rao product tensor network for efficient symmetric MIMO
Volterra identification", IFAC PapersOnLine 56-2 (2023) 7282–7287.
"""
@kwdef struct Pseudo23 <: TNPSEUDO #Struct asociated to the pseudoinverse method of 2023
    name::String = "Pseudo23"
end 

"""
    MVALS <: TNALS 
Struct asociated to the alternating least square (ALS) method of Batselier's paper:
"Tensor Network alternating linear scheme for MIMO Volterra system
identification", Automatica 84 (2017), 26-35.
"""
struct MVALS <: TNALS 
    THRESHOLD::Float64
    MAXITR::Int64
    rin::Vector{Int64}
    name::String
    function MVALS(rin)
        return new(1e-4,100,rin,"MVALS")
    end
end 

"""
    MVALS <: TNALS 
Struct asociated to the modified alternating least square (MALS) method of Batselier's paper:
"Tensor Network alternating linear scheme for MIMO Volterra system
identification", Automatica 84 (2017), 26-35.
"""
struct MVMALS <: TNALS
    THRESHOLD::Float64
    MAXITR::Int64
    rmax::Int64
    name::String
    function MVMALS(rmax)
        return new(1e-4,10,rmax,"MVMALS")
    end
end 

"""
    Linear 
Struct asociated to the complete identification problem
with a linear model. 
"""
struct Linear
    name::String
    function Linear()
        return new("Linear")
    end
end 

"""
    MPO(d)
Mutable struct for the pseudoinverse algorithms. It contains
the cores, dimensions of the cores  and number of cores for the MPO tensor
form. 
"""
mutable struct MPO
    core::Vector{Array{Float64,4}}
    n::Matrix{Int64}
    d::Int64
    function MPO(d)
        return new(Vector{Array{Float64,4}}(undef,d),ones(Int64,d,4),d)
    end
end

"""
    MPS(d)
Mutable struct for the MVALS and MVMALS models. It contains
the cores, dimensions of the cores  and number of cores for the MPS tensor
form. Notice that we use 4 dimensions for n, filling the missing dimension with ones.
"""
mutable struct MPS
    core::Vector{Array{Float64,3}}
    n::Matrix{Int64}
    d::Int64
    function MPS(d)
        return new(Vector{Array{Float64,3}}(undef,d),ones(Int64,d,4),d) #we use 4 dimensions and fill with ones
    end
end


"""
    Sweep
Mutable struct for the sweeping algorithms of MVALS and MVMALS. It contains
the main flags of the sweep: ind, ltr and itr.
"""
mutable struct Sweep
    ind::Int64 #Sweeping index
    ltr::Bool  #Left to right boolean flag
    itr::Int64 #Iteration counter
end

"""
    cores_flip(TN::MPO)
Flips the order of the cores of a TN, in such a 
way that we can reuse some code for different models. In paricular,
it is used for pseudoinverse models to harness the sim_volterraTN and
    onestep_ahead_prediction functions.

# Arguments:    
    TN::MPO : Tensor Network with MPO struct.
"""
function cores_flip(TN::MPO) 
    d = TN.d
    TN_transposed = MPO(d)
    for i=1:d
        TN_transposed.core[i] = permutedims(TN.core[d-i+1],[4,3,2,1])
        TN_transposed.n[i,:] = [TN.n[d-i+1,4],TN.n[d-i+1,3],TN.n[d-i+1,2],TN.n[d-i+1,1]]
    end
    return TN_transposed
end


"""
    symcheck(A)
Checks whether a given tensor is symmetric. It returns the sum
of the norm between the input tensor and its index permutations.

# Arguments:    
    A :: Multidimensional array. 
"""
function symcheck(A)
    d=length(size(A))
    perms=permutations([1:d;])
    s=0.0
    for item in perms
    s+=norm(A-permutedims(A,item)) 
    end
    return s
end




"""
    contract(TN)
Sums over all auxiliary indices of a Tensor Network a to return the
underlying tensor b. 
Modified from https://github.com/kbatseli/SymmetricVolterra
    # Arguments:
    TN : Tensor Network with either MPS or MPO struct.
"""
function contract(TN::Union{MPS,MPO})   
    d,n=size(TN.n) 
    b=reshape(TN.core[1],prod(TN.n[1,1:n-1]),TN.n[1,end]) #matrix
    sb=zeros(Int64,d*(n-2))
    sb[1:n-2]=TN.n[1,2:end-1]
    for i=2:d
        b=b*reshape(TN.core[i],TN.n[i,1],prod(TN.n[i,2:end])) #matrix
        sb[(i-1)*(n-2)+1:i*(n-2)]=TN.n[i,2:end-1]
        b=reshape(b,prod(sb[1:(n-2)*i]),div(prod(size(b)),prod(sb[1:(n-2)*i]))) #matrix
    end
    b=reshape(b,sb...)
    I=zeros(Int64,d*(n-2))
    for i=1:n-2
        I[(i-1)*d+1:i*d]=i:n-2:d*(n-2)
    end
    b=permutedims(b,I)
    sb=sb[I]
    s=ones(Int64,n-2)
    for i=1:n-2
        s[i]=prod(sb[(i-1)*d+1:i*d])
    end
    if length(s) != 1
        b=reshape(b,s...)
    end
    return b
end


"""
    roundTN(TN::MPO,tol)
Returns an approximation of the Tensor Network a such that the 
approximation has a relative error tol.
Modified from https://github.com/kbatseli/SymmetricVolterra

# Arguments:    
    TN::MPO : Tensor Network with MPO struct.
    tol::Float64 : Tolerance.
"""
function roundTN(TN::MPO,tol::Float64) 
    d=TN.d
    a = MPS(d)
    a.n = TN.n
    out = MPO(d)

    if d==1
        out.core[1] = TN.core[1]
        out.n = TN.n
    else              
        # right to left orthogonalization via QR
        for i=d:-1:2
                if i==d
                        Q,R=qr(transpose(reshape(TN.core[i],a.n[i,1],prod(a.n[i,2:end]))))
                else
                        Q,R=qr(transpose(reshape(a.core[i],a.n[i,1],prod(a.n[i,2:end]))))
                end
                if size(Q,2) < a.n[i,1]
                        a.n[i,end]=div(size(Q,1),prod(a.n[i,2:end-1]))
                        a.n[i,1]=size(Q,2)
                        a.core[i]=reshape(transpose(Array(Q)),size(Q,2),prod(a.n[i,2:end-1]),div(size(Q,1),prod(a.n[i,2:end-1])))
                        a.core[i-1]=reshape(reshape(TN.core[i-1],prod(a.n[i-1,1:end-1]),a.n[i-1,end])*transpose(Array(R)),a.n[i-1,1],prod(a.n[i-1,2:end-1]),size(R,1))
                        a.n[i-1,end]=size(Q,2)
                else
                        a.core[i]=reshape(transpose(Array(Q)[:,1:a.n[i,1]]),a.n[i,1],prod(a.n[i,2:end-1]),div(size(Q,1),prod(a.n[i,2:end-1])))
                        a.core[i-1]=reshape(reshape(TN.core[i-1],prod(a.n[i-1,1:end-1]),a.n[i-1,end])*transpose(Array(R)[1:a.n[i,1],:]),a.n[i-1,1],prod(a.n[i-1,2:end-1]),a.n[i-1,end])
                end
        end

        # left to right compression via truncated SVD
        delta::Float64 = tol*norm(a.core[1][:])/sqrt(d-1)
        for i=1:d-1
                U,s,V=svd(reshape(a.core[i],prod(a.n[i,1:end-1]),a.n[i,end]))
                r = 0
                while norm(s[end:-1:end-r]) < delta 
                        r=r+1
                end
                r=length(s)-r
                out.core[i]=reshape(U[:,1:r],a.n[i,1],a.n[i,2],a.n[i,3],r)
                a.n[i,end] = r
                a.core[i+1]=reshape((diagm(s[1:r])*transpose(V[:,1:r]))*reshape(a.core[i+1],a.n[i+1,1],prod(a.n[i+1,2:end])),r,prod(a.n[i+1,2:end-1]),a.n[i+1,end]) 
                a.n[i+1,1] = r
        end

        out.core[d] = reshape(a.core[d],a.n[d,:]...) 
        out.n = a.n
    end
    return out
end


"""
    sim_volterraTN(model::TNPSEUDO,TN::MPO,uin::Matrix{Float64})
    sim_volterraTN(model::TNALS,TN::MPS,uin::Matrix{Float64})
Simulates a truncated MIMO Volterra series in the TN form for
given inputs u[:,1],u[:,2],... Used for doing predictions with a
trained TN in an open loop form (inputs are not previous predictions).
For the TNPSEUDO models, the order of indices of the TN's is different,
so the original code is modified in such a way that the contraction 
of the TN is more intuitive. However, we can use the original code (TNALS models) 
by just inserting TN = cores_flip(TN) at the bebinning.
Modified from https://github.com/kbatseli/SymmetricVolterra

# Arguments: 
    model : Struct that determines the method to apply.
    TN : Tensor Network with either MPS or MPO struct.
    uin::Matrix{Float64} : Input samples.   
"""
function sim_volterraTN(model::TNPSEUDO,TN::MPO,uin::Matrix{Float64}) 
    n = TN.n[end,2]
    N = size(uin,1)
    p = size(uin,2)
    U=zeros(N,n)
    M = div(n-1,p)
    u=[zeros(M-1,p);uin]
    for i=M:N+M-1            
        temp=ones(1,n)
        for j=1:M
            temp[2+(j-1)*p:2+j*p-1]=u[i-j+1,:]                
        end   
        U[i-M+1,:]=temp
    end
    yhat=U*reshape(TN.core[1],TN.n[1,1]*TN.n[1,2],TN.n[1,3]*TN.n[1,4])
    for i=2:TN.d
        temp=Common.dotkron(yhat,U)
        yhat=temp*reshape(TN.core[i],TN.n[i,1]*TN.n[i,2],TN.n[i,3]*TN.n[i,4]) 
    end
    return yhat   
end



function sim_volterraTN(model::TNALS,TN::MPS,uin::Matrix{Float64})  
    n = TN.n[1,3] 
    l = TN.n[1,2] 
    N = size(uin,1)
    p = size(uin,2)
    M = div(n-1,p)
    U=zeros(N,n)
    u=[zeros(M-1,p);uin]
    for i=M:N+M-1            
        temp=ones(1,n)
        for j=1:M
            temp[2+(j-1)*p:2+j*p-1]=u[i-j+1,:]                
        end   
        U[i-M+1,:]=temp
    end
    yhat=U*reshape(permutedims(reshape(TN.core[1],TN.n[1,:]...),[3,1,2,4]),n,prod(TN.n[1,[1,2,4]]))
    for i=2:TN.d
        temp=Common.dotkron(yhat,U)
        yhat=reshape(temp,N*l,TN.n[i,1]*n)*reshape(TN.core[i],prod(TN.n[i,1:3]),TN.n[i,end])
        yhat=reshape(yhat,N,l*TN.n[i,end]) 
    end
    return yhat    
end

"""
    onestep_ahead_prediction(model::TNALS,TN::MPS,uin::Matrix{Float64},Ntrain::Int64,Ntest::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    onestep_ahead_prediction(model::TNPSEUDO,TN::MPO,uin::Matrix{Float64},Ntrain::Int64,Ntest::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
Simulates a truncated MIMO Volterra series in the TN form for
given inputs u[:,1],u[:,2],... Used for doing predictions with a
trained TN in an closed loop form (inputs are the previous predictions).
This version is only for the order of indices of the TN's of the
MVALS and MVMALS models. It requires the cores_flip() function to be used
with the pseudoinverse models.

# Arguments: 
    model : Struct that determines the method to apply.
    TN::MPS : Tensor Network with MPS struct.
    uin::Matrix{Float64} : Input samples.   
    Ntrain::Int64 : Number of training samples.
    Ntest::Int64 : Number of test samples.
    M::Int64 : Memory hyperparameter.
    d::Int64 : Number of cores, also nonlinearity hyperparameter.
    n::Int64 : Extended input dimension. n = p*M+1.
    l::Int64 : Output dimension.
"""
function onestep_ahead_prediction(model::TNALS,TN::MPS,uin::Matrix{Float64},Ntrain::Int64,Ntest::Int64,M::Int64,d::Int64,n::Int64,l::Int64)   
    z=ones(1,n)
    yt = Matrix{Float64}(undef,Ntest,l)
    u = copy(uin)
    p = size(u,2)
    #Initialize cores 
    V=Vector{Array{Float64,2}}(undef,d)
    V[1] = reshape(permutedims(reshape(TN.core[1],TN.n[1,:]...),[3,1,2,4]),n,prod(TN.n[1,[1,2,4]])) 
    for i=2:d
        V[i] = reshape(TN.core[i],prod(TN.n[i,1:3]),TN.n[i,end]) 
    end 
    #Loop test
    for t=1:Ntest
        #Initialize input  
        for j=1:M
            z[2+(j-1)*p:2+j*p-1]=u[Ntrain+t-j+1,:]                
        end  
        yhat=z*V[1] 
        # Tensor composition
        for i=2:d
            temp=kron(z,yhat) 
            yhat=reshape(temp,l,TN.n[i,1]*n)*V[i]  
            yhat=reshape(yhat,1,l*TN.n[i,end]) 
        end
        yt[t,:] = yhat
        u[Ntrain+t+1,:] = yhat
    end
    return yt   
end


function onestep_ahead_prediction(model::TNPSEUDO,tn::MPO,uin::Matrix{Float64},Ntrain::Int64,Ntest::Int64,M::Int64,d::Int64,n::Int64,l::Int64)   
    TN = cores_flip(tn)
    z=ones(1,n)
    yt = Matrix{Float64}(undef,Ntest,l)
    u = copy(uin)
    p = size(u,2)
    #Initialize cores 
    V=Vector{Array{Float64,2}}(undef,d)
    V[1] = reshape(permutedims(reshape(TN.core[1],TN.n[1,:]...),[3,1,2,4]),n,prod(TN.n[1,[1,2,4]])) 
    for i=2:d
        V[i] = reshape(TN.core[i],prod(TN.n[i,1:3]),TN.n[i,end]) 
    end 
    #Loop test
    for t=1:Ntest
        #Initialize input  
        for j=1:M
            z[2+(j-1)*p:2+j*p-1]=u[Ntrain+t-j+1,:]                
        end  
        yhat=z*V[1] 
        # Tensor composition
        for i=2:d
            temp=kron(z,yhat) 
            yhat=reshape(temp,l,TN.n[i,1]*n)*V[i]  
            yhat=reshape(yhat,1,l*TN.n[i,end]) 
        end
        yt[t,:] = yhat
        u[Ntrain+t+1,:] = yhat
    end
    return yt   
end


"""
    train(model::Pseudo21,U::Matrix{Float64},y::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    train(model::Pseudo23,U::Matrix{Float64},y::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    train(model::MVALS,U::Matrix{Float64},y::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    train(model::MVMALS,U::Matrix{Float64},y::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    train(model::Linear,u::Matrix{Float64},y::Matrix{Float64},M::Int64,D::Int64)
Trains a TN model, having one method for each model. 
For the moment, it only supports Pseudo21, Pseudo23,
MVALS, MVMALS and Linear.

# Arguments: 
    model : Struct asociated to the corresponding model.
    U::Matrix{Float64} : Input samples.
    y::Matrix{Float64} : Target samples.   
    Ntrain::Int64 : Number of training samples.
    M::Int64 : Memory hyperparameter.
    d::Int64 : Number of cores, also nonlinearity hyperparameter.
    n::Int64 : Extended input dimension. n = p*M+1.
    l::Int64 : Output dimension.
"""
function train(model::Pseudo21,U::Matrix{Float64},y::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    TN = rkh2tn(U,d)
    Q,s,V=svd(reshape(TN.core[d],TN.n[d,1]*n,Ntrain))
    PE_rank=binomial(n+d-1,n-1)
    Q=Q[:,1:PE_rank]
    S = diagm(s[1:PE_rank])
    V=V[:,1:PE_rank]
    TN.core[d] = reshape(transpose(transpose(y)*V*inv(S)*transpose(Q)),TN.n[d,1],n,l,1) 
    TN.n[d,:]=[TN.n[d,1],n,l,1] 
    TN3 =roundTN(TN,1e-12) #compression
    # #Checking the symmetry
    # h_hat3 = contract(TN3n)
    # issym = 0.0
    # for i=1:l
    #     issym += symcheck(reshape(h_hat3[:,i],n*ones(Int64,1,d)...))
    # end    
    # return TN3, issym
    return TN3
end

"""
    rkh2tn(U::Matrix{Float64},d::Int64) 
Feeding U to be a TRANSPOSED matrix Uin, then it returns a TN of the d-times repeated
Khatri-Rao product of Uin. 
Modified from https://github.com/kbatseli/SymmetricVolterra

# Arguments: 
    U::Matrix{Float64} : Input samples. It is fed to be transposed
    d::Int64 : number of cores, also nonlinearity hyperparameter.
"""
function rkh2tn(U::Matrix{Float64},d::Int64) 
    Uin = transpose(U)
    n,N=size(Uin)
    TN=MPO(d)
    #initialize first core
    TN.n[1,:]=[1,n,N,1]
    TN.core[1]=reshape(Uin,TN.n[1,:]...)
    
    for i=1:d-1
        temp=reshape(TN.core[i],prod(TN.n[i,1:2]),prod(TN.n[i,3:4]))
        temp=Common.khatr(temp,Uin) 
        temp=reshape(temp,TN.n[i,1]*n,n*N)
        U1,s1,V1=svd(temp)
        tol=eps(s1[1])*maximum([N,n]) 
        r=sum(s1 .> tol)
        S1 = diagm(s1[1:r])
        TN.n[i,2:end]=[n,1,r]
        TN.core[i]=reshape(U1[:,1:r],TN.n[i,:]...)
        TN.n[i+1,1:end-1]=[r,n,N]
        TN.core[i+1]=reshape(S1*transpose(V1[:,1:r]),TN.n[i+1,:]...) 
    end
    return TN
end


function train(model::Pseudo23,U::Matrix{Float64},y::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    TN,St,Qt=thinSVDTN(U,d)
    TN.core[d]=reshape(reshape(TN.core[d],prod(TN.n[d,1:3]),TN.n[d,end])*inv(St)*transpose(Qt)*y,TN.n[d,1],n,l,1)
    TN.n[d,:]=[TN.n[d,1],n,l,1]
    TN3 =roundTN(TN,1e-12) 
    # #Checking the symmetry
    # h_hat3 = contract(TN3)
    # issym = 0.0
    # for i=1:l
    #     issym += symcheck(reshape(h_hat3[:,i],n*ones(Int64,1,d)...))
    # end 
    # return TN3, issym
    return TN3
end

"""
    thinSVDTN(Uin::Matrix{Float64},d::Int64)
Computes the thin SVD in TN form.  A critical assumption is that 
the input is Persistently Exciting. 
Modified from https://github.com/kbatseli/SymmetricVolterra

# Arguments: 
    U::Matrix{Float64} : Input samples.
    d::Int64 : number of cores, also nonlinearity hyperparameter.
"""
function thinSVDTN(Uin::Matrix{Float64},d::Int64)
    N,I=size(Uin)
    U=transpose(Uin)
    TN = MPO(d)

    Vt,st,Qt=svd(U)   
    St = diagm(st)      
    TN.n[1,:] = [1,I,1,I]
    TN.core[1] = reshape(Vt,TN.n[1,:]...)
    
    for i=2:d
        rank1 = binomial(i-1+I-1,I-1)
        rank2 = binomial(i+I-1,I-1)
        Vt,st,Qt =svd(reshape(transpose(Common.dotkron(Qt*St,Uin)),rank1*I,N))
        TN.n[i,:] = [rank1,I,1,rank2]
        TN.core[i] = reshape(Vt[:,1:rank2],TN.n[i,:]...)
        St=diagm(st[1:rank2])
        Qt=Qt[:,1:rank2]
    end
    return TN, St, Qt
end



function train(model::MVALS,U::Matrix{Float64},yin::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64) 
    "Modified version of mvals.m from https://github.com/kbatseli/MVMALS"
    MAXITR = model.MAXITR
    THRESHOLD = model.THRESHOLD
    rin = model.rin
    y = reshape(transpose(yin),Ntrain*l,1) 
    r = push!(pushfirst!(copy(rin),l),1) 
    e = zeros(MAXITR)

    Vp=Vector{Matrix{Float64}}(undef,d)
    Vm=Vector{Matrix{Float64}}(undef,d)
    if l==1
        Vm[1]=ones(Ntrain,1) 
    else
        Vm[1]=Matrix{Float64}(I, l, l) 
    end
    Vp[d]=ones(Ntrain,1) 

    TN = MPS(d)
    TN.core[1] = rand(r[1],n,r[2])
    TN.core[1]=TN.core[1]./norm(TN.core[1]) #normalize the first tensor
    TN.n[1,:]=[1,r[1],n,r[2]] 
    for i=d:-1:2
        TN.n[i,:]=[r[i],1,n,r[i+1]]
        F=qr(rand(n*r[i+1],r[i])) 
        TN.core[i] = permutedims(reshape(Array(F.Q),r[i+1],n,r[i]),[3,2,1])   
        Vp[i-1] = Common.dotkron(Vp[i],U)*reshape(permutedims(TN.core[i],[3,2,1]),r[i+1]*n,r[i]) 
    end

    e[1]=THRESHOLD+1.0 # We always do at least 1 core update
    sweep = Sweep(1,true,1)                  
    
    while sweep.itr < MAXITR && e[sweep.itr] > THRESHOLD
        updateTTmvals!(TN.core,Vm,Vp,U,y,r,e,Ntrain,sweep,M,n,l)
        updatesweep_mvals!(sweep,d)
    end  

    # return TN,e   
    return TN
end


function updatesweep_mvals!(sweep::Sweep,d) 
    if sweep.ltr
        sweep.ind=sweep.ind+1
        if sweep.ind== d                
            sweep.ltr=false
        end
    else
        sweep.ind=sweep.ind-1
        if sweep.ind== 1                
            sweep.ltr=true
        end
    end
end



function updateTTmvals!(TN_core,Vm,Vp,U,y,r,e,N,sweep::Sweep,M,n,l) 
    #first construct the linear subsystem matrix
    i = sweep.ind
    A = compute_A_mvals(i,Vm[i],Vp[i],U,r[i],r[i+1],N,n,l)::Matrix{Float64} # N*l x r[i]*n*r[i+1]
    g=pinv(A)*y 
    # g=ridge(A,y,λ)
    sweep.itr += 1
    e[sweep.itr]=norm(A[l*M+1:end,:]*g-y[l*M+1:end])/norm(y[l*M+1:end])
       
    if sweep.ltr
        # left-to-right sweep, generate left orthogonal cores and update vk1
        Q,R = qr(reshape(g,r[i]*n,r[i+1])) 
        TN_core[i]=reshape(Array(Q)[:,1:r[i+1]],r[i],n,r[i+1])
        TN_core[i+1]=reshape(Array(R)[1:r[i+1],:]*reshape(TN_core[i+1],r[i+1],(n)*r[i+2]),r[i+1],n,r[i+2])
        if l==1
            Vm[i+1]=Common.dotkron(Vm[i],U)*reshape(TN_core[i],r[i]*n,r[i+1])  
        elseif i==1
            temp1=U*reshape(permutedims(TN_core[i],[2,1,3]),n,r[i]*r[i+1])::Matrix{Float64}
            Vm[i+1]=reshape(temp1,N,r[i]*r[i+1])           
        else
            temp2=reshape(Common.dotkron(Vm[i],U),N*l,r[i]*n)*reshape(TN_core[i],r[i]*n,r[i+1])::Matrix{Float64}
            Vm[i+1]=reshape(temp2,N,l*r[i+1])
        end
    else
    # right-to-left sweep, generate right orthogonal cores and update vk2
        Q,R = qr(transpose(reshape(g,r[i],n*r[i+1]))) 
        TN_core[i]=reshape(transpose(Array(Q)[:,1:r[i]]),r[i],n,r[i+1])
        TN_core[i-1]=reshape(reshape(TN_core[i-1],r[i-1]*n,r[i])*transpose(Array(R)[1:r[i],:]),r[i-1],n,r[i])
        Vp[i-1]=Common.dotkron(Vp[i],U)*reshape(permutedims(TN_core[i],[3,2,1]),r[i+1]*n,r[i])     
    end
end

function compute_A_mvals(i,Vmi,Vpi,U,ri,ri1,N,n,l)
    if l==1 #MISO Volterra
        A=Common.dotkron(Vmi,U,Vpi)
    elseif i == 1
        A=kron(Common.dotkron(U,Vpi),Vmi)
    else
        A1=Common.dotkron(Vmi,U,Vpi)
        A2=reshape(A1,N,l,ri*n*ri1)       
        A3=permutedims(A2,[2,1,3])
        A=reshape(A3,N*l,ri*n*ri1)
    end
    return A
end

function train(model::MVMALS,uin::Matrix{Float64},yin::Matrix{Float64},Ntrain::Int64,M::Int64,d::Int64,n::Int64,l::Int64)
    "Modified version of mvmals.m from https://github.com/kbatseli/MVMALS"
    MAXITR = model.MAXITR
    THRESHOLD = model.THRESHOLD
    rmax = model.rmax
    p = size(uin,2)
    y = reshape(transpose(yin),Ntrain*l,1) 
    r = pushfirst!(ones(Int64,d),l) #initialize TN ranks to l and all 1's 
    e = zeros(MAXITR)
    uextended=[zeros(M-1,p);uin]

    TN = MPS(d)
    TN.core[1] = rand(r[1],n,r[2])
    TN.core[1]=TN.core[1]./norm(TN.core[1]) #normalize the first tensor
    TN.n[1,:]=[1,r[1],n,r[2]] 
    for i=d:-1:2
        TN.n[i,:]=[r[i],1,n,r[i+1]]
        F=qr(rand(n*r[i+1],r[i])) 
        TN.core[i] = permutedims(reshape(Array(F.Q),r[i+1],n,r[i]),[3,2,1])   
    end

    yhatp = sim_volterraTN(model,TN,uin)
    yhat = reshape(transpose(yhatp),Ntrain*l,1)
    e[1]=norm(y[l*M+1:end]-yhat[l*M+1:end])/norm(y[l*M+1:end])
               
    sweep = Sweep(1,true,1)

    while (sweep.itr<2) || ( (e[sweep.itr] < e[sweep.itr-1]) && (sweep.itr < MAXITR) && e[sweep.itr] > THRESHOLD)
        updateTTmvmals!(TN,uextended,y,r,sweep,Ntrain,rmax,M,d,p,n,l)
        if (sweep.ind==d-1 && sweep.ltr) || (sweep.ind==1 && ~sweep.ltr) # check whether half a sweep passed
            sweep.itr=sweep.itr+1
            yhatp = sim_volterraTN(model,TN,uin)
            yhat = reshape(transpose(yhatp),Ntrain*l,1) 
            e[sweep.itr]=norm(y[l*M+1:end]-yhat[l*M+1:end])/norm(y[l*M+1:end])
        end
        updatesweep_mvmals!(sweep,d)
    end  

    # return TN,r,e
    return TN
end


function updatesweep_mvmals!(sweep::Sweep,d) 
    if sweep.ltr
        if sweep.ind < d-1 
            sweep.ind=sweep.ind+1   
        else            
            sweep.ltr=false
        end
    else
        if sweep.ind > 1   
            sweep.ind=sweep.ind-1
        else             
            sweep.ltr=true
        end
    end
end


function updateTTmvmals!(TN::MPS,uextended,y,r,sweep::Sweep,N,rmax,M,d,p,n,l) 
    #first construct the linear subsystem matrix
    i = sweep.ind
    A = compute_A_mvmals(TN.core,i,uextended,r,M,d,p,N,n,l) # N*l x r[i]*n^2*r[i+2]
    gp=pinv(A)*y
    # gp=ridge(A,y,λ)
    g=reshape(gp,r[i]*n,n*r[i+2])
    Ut,st,Vt=svd(g)
    tol=eps(st[1])*maximum(size(g)) 
    rankg=min(sum(st .> tol),rmax)
    St = diagm(st[1:rankg]) 
    TN.n[i,end]=rankg #update r[i+1]
    TN.n[i+1,1]=rankg #update r[i+1]
    r[i+1]=rankg #update r[i+1]
    if sweep.ltr
        # left-to-right sweep, generate left orthogonal cores
        TN.core[i]=reshape(Ut[:,1:rankg],r[i],n,rankg)
        TN.core[i+1]=reshape(St*transpose(Vt[:,1:rankg]),rankg,n,r[i+2])
    else
        # right-to-left sweep, generate right orthogonal cores
        TN.core[i]=reshape(Ut[:,1:rankg]*St,r[i],n,rankg)
        TN.core[i+1]=reshape(transpose(Vt[:,1:rankg]),rankg,n,r[i+2])
    end        
end


function compute_A_mvmals(TN_core,sweepind,uextended,r,M,d,p,N,n,l)
    A = zeros(N*l,n^2*r[sweepind]*r[sweepind+2])
    for i=M:N+M-1
        ui=zeros(p*M+1,1)
        ui[1]=1
        for j=1:M
            ui[2+(j-1)*p:2+j*p-1]=transpose(uextended[i-j+1,:])               
        end     
        vk1=Matrix{Float64}(I, l, l)  # initialize v_{k-1}
        vk2=1.0                  # initialize v_{k+2}
        for j=1:sweepind-1
           vk1=vk1*transpose(reshape(reshape(permutedims(TN_core[j],[3,1,2]),r[j+1]*r[j],n)*ui,r[j+1],r[j]))
        end
        for j=sweepind+2:d
            vk2=vk2*transpose(reshape(reshape(permutedims(TN_core[j],[3,1,2]),r[j+1]*r[j],n)*ui,r[j+1],r[j]))
        end        
        A[(i-M)*l+1:(i-M+1)*l,:]=Common.mkron(transpose(vk2),Common.mkron(transpose(ui),2),vk1)
    end
    return A
end

function train(model::Linear,u::Matrix{Float64},y::Matrix{Float64},M::Int64,D::Int64)
    U = Common.makeU(u,M,D)
    weights = pinv(U)*y 
    return weights
end

end #end of module
