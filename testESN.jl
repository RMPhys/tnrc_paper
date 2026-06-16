using Pkg
Pkg.activate(".")  # Activates the environment in the current directory
include("src/esnmodule.jl")
include("src/common.jl")
import .ESNmodule 
import .Common 
using NPZ # For loading data
using ArgParse
using BenchmarkTools
const folder_in = "data"
const folder_out = "output"



function testing_VPT(Nwtr::Int64,washout::Int64,Ntest::Int64,systems_list::Vector{String},
    p_list::Vector{Int64},lyap_list::Vector{Float64},sampling_list::Vector{Float64},
    hyparam::Matrix{Tuple{Float64,Float64,Int64,Float64}},ind_list::Vector{Int64})
    number_systems = length(systems_list)
    realizations = 100
    Nsync = 5000 # Steps to sync the reservoir
    Ntesteff = 4000 # for each window
    L = Nsync + Ntesteff # complete length of each window
    Ntotal = Ntest+Nsync # Maximum size to divide in equidistant windows for each realization 
    S = floor(Int64,(Ntotal-L)/(realizations-1)) #initial time-step of the second window
    VPT_list = Matrix{Float64}(undef,realizations,number_systems)
    for i=1:number_systems
        p = p_list[i]
        tupla = hyparam[ind_list[i]]
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_test.npy")[:,1:p]
        u = (u .- minimum(u[washout+1:Nwtr,:],dims=1)) ./ (maximum(u[washout+1:Nwtr,:],dims=1) - minimum(u[washout+1:Nwtr,:],dims=1))
        E_bar = Common.compute_E_bar(u,Nwtr)
        yin = u[2:Nwtr+Ntest+1,:] #We define the target as predicting one time step.
        esn = ESNmodule.ESNVanilla(tupla...,p) #RC model
        weights, x0 = ESNmodule.train(esn,u[1:Nwtr,:],yin[1:Nwtr,:],Nwtr,washout)
        ytest = ESNmodule.pred_closedloop(esn,u[Nwtr+1,:],weights,x0,Ntesteff)
        VPT_list[1,i] = Common.compute_VPT(yin[Nwtr+1:Nwtr+Ntesteff,:],ytest,lyap_list[i],sampling_list[i],E_bar)
        ####################################
        ueff = u[Nwtr-Nsync+1:Nwtr+Ntest,:] # Long window of inputs for sync and pred 
        yeff = yin[Nwtr-Nsync+1:Nwtr+Ntest,:]; # Long window of outputs for sync and pred
        for s=2:realizations
            us = ueff[1+(s-1)*S:(s-1)*S+Nsync+1,:]  #we feed one more point for the onestep_ahead_prediction algorithm
            ys = yeff[1+(s-1)*S:(s-1)*S+L,:]
            x0  = ESNmodule.washout_phase(esn,us[1:Nsync,:],Nsync)
            ytest = ESNmodule.pred_closedloop(esn,us[Nsync+1,:],weights,x0,Ntesteff)
            VPT_list[s,i] = Common.compute_VPT(ys[Nsync+1:L,:],ytest,lyap_list[i],sampling_list[i],E_bar)
        end 
    end
    return VPT_list
end

function  testing_Wass(Nwtr::Int64,washout::Int64,Ntest::Int64,
    systems_list::Vector{String},p_list::Vector{Int64},
    hyparam::Matrix{Tuple{Float64,Float64,Int64,Float64}},ind_list::Vector{Int64})
    number_systems = length(systems_list)
    Wass_list = Vector{Float64}(undef,number_systems)
    for i=1:number_systems
        p = p_list[i]
        tupla = hyparam[ind_list[i]]
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_test.npy")[:,1:p]
        u = (u .- minimum(u[washout+1:Nwtr,:],dims=1)) ./ (maximum(u[washout+1:Nwtr,:],dims=1) - minimum(u[washout+1:Nwtr,:],dims=1))
        yin = u[2:Nwtr+Ntest+1,:] #We define the target as predicting one time step.
        esn = ESNmodule.ESNVanilla(tupla...,p) #RC model
        weights, x0 = ESNmodule.train(esn,u[1:Nwtr,:],yin[1:Nwtr,:],Nwtr,washout)
        ytest = ESNmodule.pred_closedloop(esn,u[Nwtr+1,:],weights,x0,Ntest)
        Wass_list[i] = Common.metric_val(Common.Metric_Wass(),yin[Nwtr+1:Nwtr+Ntest,:],ytest,Ntest)
    end
    return Wass_list
end

function training_times(Nwtr::Int64,washout::Int64,
    systems_list::Vector{String},p_list::Vector{Int64},
    hyparam::Matrix{Tuple{Float64,Float64,Int64,Float64}},ind_list::Vector{Int64})
    number_systems = length(systems_list)
    times = Vector{Float64}(undef,number_systems)
    for i=1:number_systems
        p = p_list[i]
        tupla = hyparam[ind_list[i]]
        esn = ESNmodule.ESNVanilla(tupla...,p) #RC model
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")[:,1:p]
        u = (u .- minimum(u[washout+1:Nwtr,:],dims=1)) ./ (maximum(u[washout+1:Nwtr,:],dims=1) - minimum(u[washout+1:Nwtr,:],dims=1))
        yin = u[2:Nwtr+1,:] #We define the target as predicting one time step.
        times[i] = @belapsed ESNmodule.train($esn,$u[1:$Nwtr,:],$yin[1:$Nwtr,:],$Nwtr,$washout) #always in seconds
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
    args = get_parse()
    washout = 5000 
    Ntrain = 10000
    Ntest = 5000
    Nwtr = Ntrain+washout
    model_name = "ESN"

    if args["metric"] == "Wass"
        metric = Common.Metric_Wass(); #metric of the validation
    elseif args["metric"] == "NMSE"
        metric = Common.Metric_NMSE(); #metric of the validation
    else
        error("Metric not recognized. Please choose between 'Wass' and 'NMSE'.")
    end

    if args["task"] == "Memory"
        p_list = ones(Int64,length(systems_list))
        Nr = 500 #Number of neurons
        namme = "Memory_$(metric.name)"
    elseif args["task"] == "Memoryless"
        p_list = npzread("$folder_in/dimension_list.npy")
        Nr = 300 #Number of neurons
        namme = "Memoryless_$(metric.name)"
    else 
        error("Task not recognized. Please choose between 'Memory' and 'Memoryless'.")
    end

    # ESN hyperparameters
    ρ_ = collect(range(0.0,1.5,step=0.1)) #Spectral radius of the connectivity matrix
    λ_ = [1.0e-1,1.0e-2,1.0e-3,1.0e-4,1.0e-5,1.0e-6,1.0e-7,1.0e-8,1.0e-9,1.0e-10,1.0e-11,1.0e-12,1.0e-13] #Regularization hyperparameter
    g = 1.0

    allhyparam = (ρ_,λ_,Nr,g)
    
    hyparam = collect(Iterators.product(allhyparam...))

    #Test
    lyap_list = npzread("$folder_in/lyap_list.npy")
    period_list = npzread("$folder_in/period_list.npy")
    sampling_list = period_list ./ 100
    ind_list = npzread("$folder_out/Numerics/ind_list_$(namme)_$(model_name).npy")

    VPT_list = testing_VPT(Nwtr,washout,Ntest,systems_list,p_list,lyap_list,sampling_list,hyparam,ind_list)
    npzwrite("$folder_out/Numerics/VPT_$(namme)_$(model_name).npy",VPT_list)
    Wass_list = testing_Wass(Nwtr,washout,Ntest,systems_list,p_list,hyparam,ind_list)
    npzwrite("$folder_out/Numerics/climate_$(namme)_$(model_name).npy",Wass_list)
    times = training_times(Nwtr,washout,systems_list,p_list,hyparam,ind_list)
    npzwrite("$folder_out/Numerics/times_$(namme)_$(model_name).npy",times)
end 

main()