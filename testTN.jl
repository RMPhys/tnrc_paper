using Pkg
Pkg.activate(".")  # Activates the environment in the current directory
include("src/tnmodule.jl")
include("src/common.jl")
import .TNmodule 
import .Common 
using NPZ # For loading data
using ArgParse
using BenchmarkTools
const folder_in = "data"
const folder_out = "output"



function testing_VPT(model::TNmodule.TNPSEUDO,washout::Int64,Ntest::Int64,Ntrain::Int64,systems_list::Vector{String},
    lyap_list::Vector{Float64},sampling_list::Vector{Float64},p_list::Vector{Int64},
    Dopt::Vector{Int64},Mopt::Vector{Int64})
    number_systems = length(systems_list)
    realizations = 100
    Nsync = 5000
    Ntesteff = 4000 # for each window
    L = Nsync + Ntesteff # length of each window
    Ntotal = Ntest+Nsync # Total length to divide in equidistant windows for each realization 
    Nwtr = washout+Ntrain
    S = floor(Int64,(Ntotal-L)/(realizations-1)) #initial time-step of the second window
    VPT_list = Matrix{Float64}(undef,realizations,number_systems)
    for i=1:number_systems
        p = p_list[i]
        l = copy(p) 
        D = Dopt[i]
        M = Mopt[i]
        n = p*M+1 
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_test.npy")[:,1:p]
        u = (u .- minimum(u[washout+1:Nwtr,:],dims=1)) ./ (maximum(u[washout+1:Nwtr,:],dims=1) - minimum(u[washout+1:Nwtr,:],dims=1))
        E_bar = Common.compute_E_bar(u,Nwtr)
        yin = u[2:Nwtr+Ntest+1,:] #We define the target as predicting one time step.
        U = Common.makeU(u[washout-M+2:Nwtr,:],M,1) #Only the U for training
        tn = TNmodule.train(model,U[M:end,:],yin[washout+1:Nwtr,:],Ntrain,M,D,n,l) 
        ytest = TNmodule.onestep_ahead_prediction(model,tn,u[washout+1:Nwtr+Ntesteff+1,:],Ntrain,Ntesteff,M,D,n,l) #we feed N+1 points (one more for the Ntest loop)
        VPT_list[1,i] = Common.compute_VPT(yin[Nwtr+1:Nwtr+Ntesteff,:],ytest,lyap_list[i],sampling_list[i],E_bar)
        ####################################
        ueff = u[Nwtr-Nsync+1:Nwtr+Ntest,:] # Long window of inputs for sync and pred 
        yeff = yin[Nwtr-Nsync+1:Nwtr+Ntest,:]; # Long window of outputs for sync and pred
        for s=2:realizations
            us = ueff[1+(s-1)*S:(s-1)*S+L+1,:]  #we feed one more point for the onestep_ahead_prediction algorithm
            ys = yeff[1+(s-1)*S:(s-1)*S+L,:]
            ytest = TNmodule.onestep_ahead_prediction(model,tn,us[1:L+1,:],Nsync,Ntesteff,M,D,n,l) #we feed N+1 points (one more for the Ntest loop)
            VPT_list[s,i] = Common.compute_VPT(ys[Nsync+1:L,:],ytest,lyap_list[i],sampling_list[i],E_bar)
        end 
    end
    return VPT_list
end


function testing_Wass(model::TNmodule.TNPSEUDO,washout::Int64,Ntest::Int64,Ntrain::Int64,
    systems_list::Vector{String},p_list::Vector{Int64},Dopt::Vector{Int64},Mopt::Vector{Int64})
    number_systems = length(systems_list)
    Nwtr = washout+Ntrain
    Wass_list = Vector{Float64}(undef,number_systems)
    for i=1:number_systems
        p = p_list[i]
        l = copy(p) 
        D = Dopt[i]
        M = Mopt[i]
        n = p*M+1 
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_test.npy")[:,1:p]
        u = (u .- minimum(u[washout+1:Nwtr,:],dims=1)) ./ (maximum(u[washout+1:Nwtr,:],dims=1) - minimum(u[washout+1:Nwtr,:],dims=1))
        yin = u[2:Nwtr+Ntest+1,:] #We define the target as predicting one time step.
        U = Common.makeU(u[washout-M+2:Nwtr,:],M,1) #Only the U for training
        tn = TNmodule.train(model,U[M:end,:],yin[washout+1:Nwtr,:],Ntrain,M,D,n,l) 
        ytest = TNmodule.onestep_ahead_prediction(model,tn,u[washout+1:Nwtr+Ntest+1,:],Ntrain,Ntest,M,D,n,l) #we feed N+1 points (one more for the Ntest loop)
        Wass_list[i] = Common.metric_val(Common.Metric_Wass(),yin[Nwtr+1:Nwtr+Ntest,:],ytest,Ntest)
    end
    return Wass_list
end

function training_times(model::TNmodule.TNPSEUDO,Nwtr::Int64,washout::Int64,Ntrain::Int64,
    systems_list::Vector{String},p_list::Vector{Int64},Dopt::Vector{Int64},Mopt::Vector{Int64})
    number_systems = length(systems_list)
    times = Vector{Float64}(undef,number_systems)
    for i=1:number_systems
        p = p_list[i]
        D = Dopt[i]
        M = Mopt[i]
        l = copy(p) 
        n = p*M+1 
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")[:,1:p]
        u = (u .- minimum(u[washout+1:Nwtr,:],dims=1)) ./ (maximum(u[washout+1:Nwtr,:],dims=1) - minimum(u[washout+1:Nwtr,:],dims=1))
        yin = u[2:Nwtr+1,:] #We define the target as predicting one time step.
        t_U = @belapsed Common.makeU($u[$washout-$M+2:$Nwtr,:],$M,1) #time to make the U matrix for training
        U = Common.makeU(u[washout-M+2:Nwtr,:],M,1) #Only the U for training
        times[i] = t_U + @belapsed TNmodule.train($model,$U[$M:end,:],$yin[$washout+1:$Nwtr,:],$Ntrain,$M,$D,$n,$l) #always in seconds
    end
    return times
end

"""
    get_parse()
    Parse the arguments for the optimization of the ESN model
"""
function get_parse()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--metric"
            help = "Type of metric for the test"
            range_tester = in(["Wass","NMSE"])
            arg_type = String
            required = true

        "--task"
            help = "Type of task for the test"
            range_tester = in(["Memory","Memoryless"])
            arg_type = String
            required = true
    end
    return parse_args(ARGS, s)
end
"""
    main()
    Main function for the optimization of the ESN model
"""
function main()

    systems_list = String[] #List of the systems in alphabetic order
    open("$folder_in/systems_list.txt", "r") do f
        for ln in eachline(f)
            push!(systems_list,ln)
        end
    end
    number_systems = length(systems_list)
    args = get_parse()
    washout = 5000 
    Ntrain = 10000
    Ntest = 5000
    Nwtr = washout + Ntrain
    model_name = "TN"

    if args["metric"] == "Wass"
        metric = Common.Metric_Wass() #metric of the validation
    elseif args["metric"] == "NMSE"
        metric = Common.Metric_NMSE() #metric of the validation
    else
        error("Metric not recognized. Please choose between 'Wass' and 'NMSE'.")
    end

    if args["task"] == "Memory"
        p_list = ones(Int64,number_systems)
        M_ = [1,2,3,4,5,6,7,8,9,10] # For p = 1, M = 10, D = 4, Ntrain > R=1001
        namme = "Memory_$(metric.name)"
    elseif args["task"] == "Memoryless"
        p_list = npzread("$folder_in/dimension_list.npy")
        M_ = [1,2,3,4] # For p = 4, M = 4, D = 4, Ntrain > R = 4845;  For p = 4, M = 5 , D = 4, Ntrain > R = 10626
        namme = "Memoryless_$(metric.name)"
    else 
        error("Task not recognized. Please choose between 'Memory' and 'Memoryless'.")
    end
    D_ = [2,3,4]
    model = TNmodule.Pseudo23() #TN model

    #Test

    lyap_list = npzread("$folder_in/lyap_list.npy")
    period_list = npzread("$folder_in/period_list.npy")
    sampling_list = period_list ./ 100
    ind_list = npzread("$folder_out/Numerics/ind_list_$(namme)_$(model_name).npy")
    Dopt = Vector{Int64}(undef,number_systems)
    Mopt = Vector{Int64}(undef,number_systems)
    for i in 1:length(systems_list)
        Dopt[i] = D_[ind_list[1,i]]
        Mopt[i] = M_[ind_list[2,i]]
    end

    VPT_list = testing_VPT(model,washout,Ntest,Ntrain,systems_list,lyap_list,sampling_list,p_list,Dopt,Mopt)
    npzwrite("$folder_out/Numerics/VPT_$(namme)_$(model_name).npy",VPT_list)
    Wass_list = testing_Wass(model,washout,Ntest,Ntrain,systems_list,p_list,Dopt,Mopt)
    npzwrite("$folder_out/Numerics/climate_$(namme)_$(model_name).npy",Wass_list)
    times = training_times(model,Nwtr,washout,Ntrain,systems_list,p_list,Dopt,Mopt)
    npzwrite("$folder_out/Numerics/times_$(namme)_$(model_name).npy",times)
end 

main()
