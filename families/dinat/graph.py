# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DiNAT topology with explicit dilated-neighborhood gathers."""
from pathlib import Path
import math
import torch
from torch.nn import functional as F


def neighborhood_indices(height, width, kernel, dilation):
    # Each residue class has its own centered, border-shifted sliding window.
    # Relative bias indexes encode key-minus-query offsets in that window.
    def axis(index, size):
        residue, rank = index % dilation, index // dilation
        count = (size - 1 - residue) // dilation + 1
        start = max(0, min(rank - kernel // 2, count - kernel))
        return residue + start * dilation, kernel - 1 - rank + start
    neighbors, biases = [], []
    for y in range(height):
        sy, by = axis(y, height)
        for x in range(width):
            sx, bx = axis(x, width)
            neighbors.append([(sy + ky*dilation)*width + sx + kx*dilation
                for ky in range(kernel) for kx in range(kernel)])
            biases.append([(by+ky)*(2*kernel-1)+bx+kx
                for ky in range(kernel) for kx in range(kernel)])
    return torch.tensor(neighbors, dtype=torch.int64), torch.tensor(biases, dtype=torch.int64)


def neighborhood_attention(query, key, value, bias, neighbors, bias_indices):
    batch, heads, length, dim = query.shape
    count = neighbors.shape[1]
    keys = key.index_select(2, neighbors.reshape(-1)).reshape(batch,heads,length,count,dim)
    values = value.index_select(2, neighbors.reshape(-1)).reshape(batch,heads,length,count,dim)
    scores = (query.unsqueeze(-2) / math.sqrt(dim) * keys).sum(-1)
    relative = bias.flatten(1).index_select(1,bias_indices.reshape(-1)).reshape(1,heads,length,count)
    probabilities = torch.softmax(scores + relative, dim=-1)
    return (probabilities.unsqueeze(-1)*values).sum(-2)


class ClassificationGraph(torch.nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        self.config=config
        self.keys={name:f"weight_{i}" for i,name in enumerate(weights)}
        self.used=set()
        for name,key in self.keys.items():
            self.register_buffer(key,weights[name].detach().to(torch.float32).contiguous())
        self.indices={}
        for stage,dilations in enumerate(config["dilations"]):
            for dilation in set(dilations):
                size=max(56//2**stage,config["kernel_size"]*dilation)
                tag=f"stage_{stage}_dilation_{dilation}"
                neighbors,bias=neighborhood_indices(size,size,config["kernel_size"],dilation)
                self.register_buffer(tag+"_neighbors",neighbors)
                self.register_buffer(tag+"_bias",bias)
                self.indices[stage,dilation]=(tag+"_neighbors",tag+"_bias")

    def weight(self,name):
        self.used.add(name)
        return getattr(self,self.keys[name])

    def linear(self,x,name):
        bias=self.weight(name+".bias") if name+".bias" in self.keys else None
        return F.linear(x,self.weight(name+".weight"),bias)

    def norm(self,x,name,dim,eps=1e-5):
        return F.layer_norm(x,(dim,),self.weight(name+".weight"),self.weight(name+".bias"),eps)

    def conv(self,x,name):
        bias=self.weight(name+".bias") if name+".bias" in self.keys else None
        return F.conv2d(x,self.weight(name+".weight"),bias,stride=2,padding=1)

    def forward(self,pixel_values):
        x=self.conv(pixel_values,"dinat.embeddings.patch_embeddings.projection.0")
        x=self.conv(x,"dinat.embeddings.patch_embeddings.projection.1").permute(0,2,3,1)
        x=self.norm(x,"dinat.embeddings.norm",self.config["embed_dim"])
        for stage,depth in enumerate(self.config["depths"]):
            size=56//2**stage
            dim=self.config["embed_dim"]*2**stage
            heads=self.config["num_heads"][stage]
            for index in range(depth):
                prefix=f"dinat.encoder.levels.{stage}.layers.{index}"
                dilation=self.config["dilations"][stage][index]
                padded=max(size,self.config["kernel_size"]*dilation)
                hidden=self.norm(x,prefix+".layernorm_before",dim,self.config["layer_norm_eps"])
                hidden=F.pad(hidden,(0,0,0,padded-size,0,padded-size))
                attention=prefix+".attention.self"
                def project(name):
                    return self.linear(hidden,attention+"."+name).reshape(1,padded*padded,heads,dim//heads).permute(0,2,1,3)
                tags=self.indices[stage,dilation]
                context=neighborhood_attention(project("query"),project("key"),project("value"),
                    self.weight(attention+".rpb"),getattr(self,tags[0]),getattr(self,tags[1]))
                context=context.permute(0,2,1,3).reshape(1,padded,padded,dim)
                context=self.linear(context,prefix+".attention.output.dense")[:,:size,:size]
                x=x+context
                hidden=self.norm(x,prefix+".layernorm_after",dim,self.config["layer_norm_eps"])
                hidden=F.gelu(self.linear(hidden,prefix+".intermediate.dense"),approximate="none")
                x=x+self.linear(hidden,prefix+".output.dense")
            if stage<3:
                prefix=f"dinat.encoder.levels.{stage}.downsample"
                x=self.conv(x.permute(0,3,1,2),prefix+".reduction").permute(0,2,3,1)
                x=self.norm(x,prefix+".norm",2*dim)
        x=self.norm(x,"dinat.layernorm",dim,self.config["layer_norm_eps"])
        return self.linear(x.mean((1,2)),"classifier")


def export_plan(module,directory: Path,verbose=False):
    import tensorrt as trt
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"graph.onnx"
    with torch.inference_mode():
        module(torch.zeros((1,3,224,224)))
        if module.used != set(module.keys):
            raise ValueError("dinat checkpoint contains unmapped tensors: "+str(sorted(set(module.keys)-module.used)))
        torch.onnx.export(module.eval(),(torch.zeros((1,3,224,224)),),str(path),
            input_names=["pixel_values"],output_names=["logits"],opset_version=17,dynamo=False)
    logger=trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder=trt.Builder(logger)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser=trt.OnnxParser(network,logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("dinat import failed: "+"\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config()
    config.builder_optimization_level=3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan=builder.build_serialized_network(network,config)
    if plan is None:
        raise RuntimeError("dinat TensorRT build failed")
    return bytes(plan)
