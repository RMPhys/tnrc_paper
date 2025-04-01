# Main script for the optimization of the TN model
using Pkg
Pkg.activate(".")  # Activates the environment in the current directory
include("src/packgs.jl")
include("src/tnmodule.jl")
import .TNmodule 
import .TNmodule.Common
using NPZ # For loading data

const folder_in = "data"
const folder_out = "output"

"""
    param_scanning(model::TNmodule.TNPSEUDO,metric::Common.Metric,washout,Nval,Ntrain,systems_list,number_systems,D_,p_list,M_)
    Grid search of the hyperparameters D and M for the TN model.
    The function returns the indices of the hyperparameters that minimize the metric.
# Arguments:
- model: TN model
- metric: metric for the validation
- washout: washout for the training
- Nval: number of validation points
- Ntrain: number of training points
- systems_list: list of the systems in alphabetic order
- number_systems: number of systems
- D_: list of the hyperparameters D
- p_list: list of the hyperparameters p
- M_: list of the hyperparameters M
# Output:
- dm_list: indices of the hyperparameters that minimize the metric
"""
function param_scanning(model::TNmodule.TNPSEUDO,metric::Common.Metric,washout,Nval,Ntrain,systems_list,number_systems,D_,p_list,M_)
    error_ = Matrix{Float64}(undef,length(D_),length(M_))
    dm_list = Matrix{Int64}(undef,2,number_systems) #list of the indices for M_ and D_
    Nwtr = Ntrain + washout
    for i=1:number_systems
        p = p_list[i]
        l = copy(p) 
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")
        yin = u[2:Nwtr+Nval+1,:] #We define the target as predicting one time step.
        for m in eachindex(M_)
            n = p*M_[m]+1 
            U = Common.makeU(u[washout+1:Nwtr,:],M_[m],1) #Only the U for training
            for d in eachindex(D_)
                tn = TNmodule.train(model,U,yin[washout+1:Nwtr,:],Ntrain,M_[m],D_[d],n,l) 
                ytest = TNmodule.onestep_ahead_prediction(model,tn,u[washout+1:Nwtr+Nval+1,:],Ntrain,Nval,M_[m],D_[d],n,l) #we feed "u" because it has Ntotal+1 points (one more for the Nval loop).
                error_[d,m] = Common.metric_val(metric,yin[Nwtr+1:Nwtr+Nval,:],ytest,Nval)
            end
        end
        error_[ isnan.(error_)] .= Inf #To filter the NaN's
        min_dm = argmin(error_)
        dm_list[1,i] = min_dm[1]
        dm_list[2,i] = min_dm[2]
    end
    return dm_list
end

"""
    param_scanning_increasingD(model::TNmodule.TNPSEUDO,metric::Common.Metric,washout,Nval,Ntrain,systems_list,number_systems,D_,p_list,M_)
    Grid search of the hyperparameters D and M for the TN model by increasing D, reducing the computation time.
    The function returns the indices of the hyperparameters that minimize the metric.
    In our paper, it only reduced in two minutes the total optimization time (from 66 mins to 64 mins), 
    but it can be useful for larger scannings.
    
# Arguments:
- model: TN model
- metric: metric for the validation
- washout: washout for the training
- Nval: number of validation points
- Ntrain: number of training points
- systems_list: list of the systems in alphabetic order
- number_systems: number of systems
- D_: list of the hyperparameters D
- p_list: list of the hyperparameters p
- M_: list of the hyperparameters M
# Output:
- dm_list: indices of the hyperparameters that minimize the metric
"""
function param_scanning_increasingD(model::TNmodule.TNPSEUDO,metric::Common.Metric,washout,Nval,Ntrain,systems_list,number_systems,D_,p_list,M_)
    error_ = Matrix{Float64}(undef,length(D_),length(M_))
    dm_list = Matrix{Int64}(undef,2,number_systems) #list of the indices for M_ and D_
    Nwtr = Ntrain + washout
    Dmax = maximum(D_)
    for i=1:number_systems
        p = p_list[i]
        l = copy(p) 
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")
        yin = u[2:Nwtr+Nval+1,:] #We define the target as predicting one time step.
        TN =TNmodule.MPO(Dmax)
        for m in eachindex(M_)
            n = p*M_[m]+1 
            U = Common.makeU(u[washout+1:Nwtr,:],M_[m],1) #Only the U for training
            indexD = 1
            Vt,st,Qt=svd(transpose(U))   
            St = diagm(st)      
            TN.n[1,:] = [1,n,1,n]
            TN.core[1] = reshape(Vt,TN.n[1,:]...)
            for d=1:Dmax
                if d==1
                   continue # need to define Qt out of the if condition
                else 
                    rank1 = binomial(d-1+n-1,n-1)
                    rank2 = binomial(d+n-1,n-1)
                    Vt,st,Qt =svd(reshape(transpose(Common.dotkron(Qt*St,U)),rank1*n,Ntrain))
                    TN.n[d,:] = [rank1,n,1,rank2]
                    TN.core[d] = reshape(Vt[:,1:rank2],TN.n[d,:]...)
                    St=diagm(st[1:rank2])
                    Qt=Qt[:,1:rank2]
                end
                if d in D_  #In this way you don't need to use consecutive d's
                    tn_d = TNmodule.MPO(d)
                    for j=1:d-1
                        tn_d.n[j,:] = TN.n[j,:]
                        tn_d.core[j] = TN.core[j]
                    end
                    tn_d.core[d]=reshape(reshape(TN.core[d],prod(TN.n[d,1:3]),TN.n[d,end])*inv(St)*transpose(Qt)*yin[washout+1:Nwtr,:],TN.n[d,1],n,l,1)
                    tn_d.n[d,:]=[TN.n[d,1],n,l,1]
                    tn_d =TNmodule.roundTN(tn_d,1e-12)
                    ytest = TNmodule.onestep_ahead_prediction(model,tn_d,u[washout+1:Nwtr+Nval+1,:],Ntrain,Nval,M_[m],D_[indexD],n,l) #we feed "u" because it has Ntotal+1 points (one more for the Nval loop).
                    error_[indexD,m] = Common.metric_val(metric,yin[Nwtr+1:Nwtr+Nval,:],ytest,Nval)
                    indexD += 1
                end 
            end
        end
        error_[ isnan.(error_)] .= Inf #To filter the NaN's
        min_dm = argmin(error_)
        dm_list[1,i] = min_dm[1]
        dm_list[2,i] = min_dm[2]
    end
    return dm_list
end

"""
    main()
    Main function for the optimization of the TN model
"""
function main()
    # Dataset
    p_list = npzread("$folder_in/dimension_list.npy")

    systems_list = String[] #List of the systems in alphabetic order
    open("$folder_in/systems_list.txt", "r") do f
        for ln in eachline(f)
            push!(systems_list,ln)
        end
    end
    number_systems = length(systems_list)

    # Training and validation hyperparameters
    Nval = 5000
    Ntrain = 5000
    washout = 1000 # Needed to compare with the ESN!

    D_ = [2,3,4] #Hyperparameter of the nonlinear degree for the validation
    M_ = [1,2,3,4] #Hyperparameter of the memory for the validation
    model = TNmodule.Pseudo23() #TN model
    metric = Common.Metric_Wass(); #metric of the validation

    #Optimization

    dm_list = param_scanning(model,metric,washout,Nval,Ntrain,systems_list,number_systems,D_,p_list,M_)
    npzwrite("$folder_out/Numerics/dm_list_$(metric.name)_$(model.name)_Ntrain$(Ntrain)_Nval$(Nval).npy",dm_list)
end

main()