# Main script for the optimization of the ESN model
using Pkg
Pkg.activate(".")  # Activates the environment in the current directory
include("src/esnmodule.jl")
include("src/common.jl")
import .ESNmodule 
import .Common 
using NPZ # For loading data
using ArgParse


const folder_in = "data"
const folder_out = "output"

"""
    get_parse()
    Parse the arguments for the optimization of the ESN model
"""
function get_parse()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--metric"
            help = "Type of metric for the validation"
            range_tester = in(["Wass","NMSE"])
            arg_type = String
            required = true

        "--task"
            help = "Type of task for the validation"
            range_tester = in(["Memory","Memoryless"])
            arg_type = String
            required = true
    end
    return parse_args(ARGS, s)
end



"""
        param_scanning(metric::Common.Metric,Nwtr::Int64,washout::Int64,Nval::Int64,systems_list::Vector{String},p_list::Vector{Int64},hyparam::Matrix{Tuple{Float64,Float64,Int64,Float64}},nslices::Int64)
        Function for the optimization of the ESN model. It scans the hyperparameter space and returns the indices of the best hyperparameters for each system.
    """

function param_scanning(metric::Common.Metric,Nwtr::Int64,
    washout::Int64,Nval::Int64,systems_list::Vector{String},
    p_list::Vector{Int64},hyparam::Matrix{Tuple{Float64,Float64,Int64,Float64}},nslices::Int64)
    number_systems = length(systems_list)
    ind_list = Vector{Int64}(undef,number_systems) #list of the indices for the tuples of hyparam
    Ntotal = size(npzread("$folder_in/$(systems_list[1])_sols_train.npy"),1)-1 #We substract 1 because we had 20001 points.
    L = Nwtr+Nval
    S = floor(Int64,(Ntotal-L)/(nslices-1)) #Starting point of the second slice. L+(nslices-1)*S = N
    for i=1:number_systems
        p = p_list[i]
        final_mean = zeros(Float64,length(hyparam))
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")[:,1:p]
        for s=1:nslices
            uin = u[1+(s-1)*S:(s-1)*S+L+1,:]  #we feed one more point for the onestep_ahead_prediction algorithm
            uin = (uin .- minimum(uin[washout+1:Nwtr,:],dims=1)) ./ (maximum(uin[washout+1:Nwtr,:],dims=1) - minimum(uin[washout+1:Nwtr,:],dims=1))
            yin = uin[2:L+1,:]
            j = 1
            for tupla in hyparam
                esn = ESNmodule.ESNVanilla(tupla...,p) #RC model
                weights, x0 = ESNmodule.train(esn,uin[1:Nwtr,:],yin[1:Nwtr,:],Nwtr,washout)
                ytest = ESNmodule.pred_closedloop(esn,uin[Nwtr+1,:],weights,x0,Nval)
                error_ = Common.metric_val(metric,yin[Nwtr+1:L,:],ytest,Nval)
                final_mean[j] += error_ 
                j += 1
            end
        end
        final_mean[ isnan.(final_mean)] .= Inf #To filter the NaN's
        ind_list[i] = argmin(final_mean)
    end
    return ind_list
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
    Nval = 5000
    Nwtr = Ntrain+washout
    nslices = 5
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

    #Optimization
    ind_list = param_scanning(metric,Nwtr,washout,Nval,systems_list,p_list,hyparam,nslices)
   npzwrite("$folder_out/Numerics/ind_list_$(namme)_$(model_name).npy",ind_list)
end 

main()
