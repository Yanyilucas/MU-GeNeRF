import torch
import math

"""
var_map_list : BxCx1024x64x64
estimate_mode : 1, 2, 3 
usage:
    var_map = mixture_constrain(var_map_list=var_map_list,estimate_mode=estimate_mode) "
    p_r = estimate_probability_of_confidence_interval_of_mixture_density(weight_map=weight_map,var_map=var_map,R=1.0,gaussian=False)
"""

def mixture_constrain(var_map_list,estimate_mode=1):
    if(estimate_mode==1):
        large_var_map  = var_map_list
        large_var_min = torch.as_tensor(0.1).float()
        large_var_max = torch.as_tensor(2147483648).float()
        large_var_map = large_var_min +(large_var_max - large_var_min) * torch.sigmoid(torch.log(large_var_map) - torch.log(large_var_max)) 

        var_map = large_var_map

    elif(estimate_mode==2):
        
        small_var_map, large_var_map = torch.split(var_map_list,1,dim=1)

        small_var_min = torch.as_tensor(0.1).float()
        small_var_max = torch.as_tensor(1).float()
        small_var_map = small_var_min +(small_var_max - small_var_min) * torch.sigmoid(torch.log(small_var_map) - torch.log(small_var_max)) 

        large_var_min = torch.as_tensor(2).float()
        large_var_max = torch.as_tensor(2147483648).float()
        large_var_map = large_var_min +(large_var_max - large_var_min) * torch.sigmoid(torch.log(large_var_map) - torch.log(large_var_max)) 

        var_map =  torch.cat((small_var_map, large_var_map), 1)

    elif(estimate_mode==3):

        small_var_map, large_var_map, outlier_var_map = torch.split(var_map_list,1,dim=1)

        small_var_min = torch.as_tensor(0.1).float()
        small_var_max = torch.as_tensor(1).float()
        small_var_map = small_var_min +(small_var_max - small_var_min) * torch.sigmoid(torch.log(small_var_map) - torch.log(small_var_max)) 

        large_var_min = torch.as_tensor(2).float()
        large_var_max = torch.as_tensor(65535).float()
        large_var_map = large_var_min +(large_var_max - large_var_min) * torch.sigmoid(torch.log(large_var_map) - torch.log(large_var_max)) 

        outlier_var_min = torch.as_tensor(65536).float()
        outlier_var_max = torch.as_tensor(2147483648).float()
        outlier_var_map = outlier_var_min +(outlier_var_max - outlier_var_min) * torch.sigmoid(torch.log(outlier_var_map) - torch.log(outlier_var_max)) 

        var_map =  torch.cat((small_var_map, large_var_map,outlier_var_map), 1)

    return var_map

def estimate_probability_of_confidence_interval_of_mixture_density(weight_map, var_map, R=1.0, gaussian=False):
    """Computes P_R of a mixture of probability distributions (with K components). See PDC-Net.
    Args:
        weight_map: weight maps of each component of the mixture. They are not softmaxed yet. (B, K, H, W)
        log_var_map: log variance corresponding to each component, (B, K, H, W)
        R: radius for the confidence interval
        gaussian: Mixture of Gaussian or Laplace densities?
    """
    # compute P_R of the mixture
    proba_map = torch.nn.functional.softmax(weight_map, dim=1)

    if gaussian:
        p_r = torch.sum(proba_map * (1 - torch.exp(-R ** 2 / (2 * var_map))), dim=1, keepdim=True)
    else:
        # laplace distribution
        p_r = torch.sum(proba_map * (1 - torch.exp(- math.sqrt(2)*R/torch.sqrt(var_map)))**2, dim=1, keepdim=True)
    return p_r

if __name__ == "__main__":
    # large_var_map = torch.rand(1,1,1024,64)
    # small_var_map = torch.rand(1,1,1024,64)
    # outlier_var_map = torch.rand(1,1,1024,64)

    estimate_mode = 3

    if(estimate_mode==1):
        weight_map = torch.rand(1,1,1024,64,64)
        var_map_list = torch.rand(1,1,1024,64,64)
    elif(estimate_mode==2):
        weight_map = torch.rand(1,2,1024,64,64)
        var_map_list = torch.rand(1,2,1024,64,64)
    elif(estimate_mode==3):
        weight_map = torch.rand(1,3,1024,64,64)
        var_map_list = torch.rand(1,3,1024,64,64)

    var_map = mixture_constrain(var_map_list=var_map_list,estimate_mode=estimate_mode) 

    print("var_map",var_map.shape)
    # print("var_map",var_map)
    # p_r = estimate_probability_of_confidence_interval_of_mixture_density(weight_map=weight_map,var_map=var_map,R=1.0,gaussian=False)
    if(estimate_mode==1):
        var_map = torch.mul(var_map,weight_map)
    elif(estimate_mode==2):
        small_var_map, large_var_map = torch.split(var_map,1,dim=1)
        small_weight, large_weight = torch.split(weight_map,1,dim=1)
        var_map = torch.mul(small_var_map,small_weight)+torch.mul(large_var_map,large_weight)
    elif(estimate_mode==3):
        small_var_map, large_var_map, outlier_var_map = torch.split(var_map,1,dim=1)
        small_weight, large_weight, outlier_weight = torch.split(weight_map,1,dim=1)
        var_map = torch.mul(small_var_map,small_weight) + torch.mul(large_var_map,large_weight) + torch.mul(outlier_var_map,outlier_weight)

    # print("p_r",p_r.shape)
    # print("p_r",p_r)
    print("var_map",var_map.shape)
    #print("var_map",var_map)
    # print("var_map",torch.log(var_map))

    # print("small_var_map",small_var_map.shape)
    # print("small_var_map",small_var_map)

    # print("large_var_map",large_var_map.shape)
    # print("large_var_map",large_var_map)

    # print("outlier_var_map",outlier_var_map.shape)
    # print("outlier_var_map",outlier_var_map)



