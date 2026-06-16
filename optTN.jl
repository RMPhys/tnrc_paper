# Main script for the optimization of the TN model
using Pkg
Pkg.activate(".")  # Activates the environment in the current directory
include("src/packgs.jl")
include("src/tnmodule.jl")
import .TNmodule 
import .TNmodule.Common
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

function param_scanning(model::TNmodule.TNPSEUDO,metric::Common.Metric,
    washout::Int64,Nval::Int64,Ntrain::Int64,systems_list::Vector{String},
    p_list::Vector{Int64},D_::Vector{Int64},M_::Vector{Int64},nslices::Int64)
    number_systems = length(systems_list)
    ind_list = Matrix{Int64}(undef,2,number_systems) #list of the indices for M_ and D_
    Ntotal = size(npzread("$folder_in/$(systems_list[1])_sols_train.npy"),1)-1 #We substract 1 because we had 16001 points.
    Nwtr = Ntrain + washout
    L = Nwtr+Nval
    S = floor(Int64,(Ntotal-L)/(nslices-1)) #Starting point of the second slice. L+(nslices-1)*S = N
    for i=1:number_systems
        p = p_list[i]
        l = copy(p) 
        final_mean = zeros(Float64,length(D_),length(M_))
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")[:,1:p]
        for j=1:nslices
            uin = u[1+(j-1)*S:(j-1)*S+L+1,:]  #we feed one more point for the onestep_ahead_prediction algorithm
            uin = (uin .- minimum(uin[washout+1:Nwtr,:],dims=1)) ./ (maximum(uin[washout+1:Nwtr,:],dims=1) - minimum(uin[washout+1:Nwtr,:],dims=1))
            yin = uin[2:L+1,:]
            for m in eachindex(M_)
                n = p*M_[m]+1 
                for d in eachindex(D_)
                    U = Common.makeU(uin[washout-M_[m]+2:Nwtr,:],M_[m],1) #Only the U for training, start at washout-M_[m]+2 to later truncate zeros 
                    tn = TNmodule.train(model,U[M_[m]:end,:],yin[washout+1:Nwtr,:],Ntrain,M_[m],D_[d],n,l) #U[M_[m]:end,:] to truncate the zeros at the beginning of U
                    ytest = TNmodule.onestep_ahead_prediction(model,tn,uin[washout+1:L+1,:],Ntrain,Nval,M_[m],D_[d],n,l) #we feed L+1 points (one more for the Nval loop).
                    error_ = Common.metric_val(metric,yin[Nwtr+1:L,:],ytest,Nval)
                    final_mean[d,m] += error_# We miss the /nslcies but it's not necessary for argmin()
                end
            end
        end
        final_mean[ isnan.(final_mean)] .= Inf #To filter the NaN's
        min_dm = argmin(final_mean)
        ind_list[1,i] = min_dm[1]
        ind_list[2,i] = min_dm[2]
    end
    return ind_list
end

"""
    main()
    Main function for the optimization of the TN model
"""
function main()
    # Dataset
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
    nslices = 5
    model_name = "TN"

    if args["metric"] == "Wass"
        metric = Common.Metric_Wass() #metric of the validation
    elseif args["metric"] == "NMSE"
        metric = Common.Metric_NMSE() #metric of the validation
    else
        error("Metric not recognized. Please choose between 'Wass' and 'NMSE'.")
    end

    if args["task"] == "Memory"
        p_list = ones(Int64,length(systems_list))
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

    #Optimization
    ind_list = param_scanning(model,metric,washout,Nval,Ntrain,systems_list,p_list,D_,M_,nslices)
    npzwrite("$folder_out/Numerics/ind_list_$(namme)_$(model_name).npy",ind_list)
end

main()
