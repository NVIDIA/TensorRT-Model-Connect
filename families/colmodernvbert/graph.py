# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lower the publisher's ONNX operators and compile semantic components.

The engines take and return the publisher's tensor types in every build; an FP16
build runs every floating-point operation in FP16 between those casts.
"""
from pathlib import Path
import copy
import numpy as np
import onnx
from onnx import helper,numpy_helper


def lower_operators(graph):
    nodes=[]
    for node in graph.node:
        for attr in node.attribute:
            if attr.type==onnx.AttributeProto.GRAPH:
                lower_operators(attr.g)
        if node.op_type=="LayerNormalization":
            if any(value and any(value in user.input for user in graph.node) for value in node.output[1:]):
                raise NotImplementedError("colmodernvbert requires unused auxiliary normalization outputs")
            del node.output[1:]
        if node.op_type!="MultiHeadAttention":
            nodes.append(node)
            continue
        attrs={a.name:helper.get_attribute_value(a) for a in node.attribute}
        if (node.domain!="com.microsoft" or len(node.input)!=3 or len(node.output)!=1
                or attrs!={"num_heads":12,"scale":0.125}):
            raise NotImplementedError("colmodernvbert requires the published vision attention geometry")
        stem=node.name+"_mathematical"
        def tensor(key,value):
            name=stem+"_"+key
            graph.initializer.append(numpy_helper.from_array(value,name))
            return name
        shape=tensor("heads",np.array([0,0,12,64],dtype=np.int64))
        outshape=tensor("output",np.array([0,0,768],dtype=np.int64))
        scale=tensor("scale",np.array(0.125,dtype=np.float32))
        def op(kind,inputs,key,**attributes):
            output=stem+"_"+key
            nodes.append(helper.make_node(kind,inputs,[output],name=output,**attributes))
            return output
        q=op("Transpose",[op("Reshape",[node.input[0],shape],"q")],"qt",perm=[0,2,1,3])
        k=op("Transpose",[op("Reshape",[node.input[1],shape],"k")],"kt",perm=[0,2,3,1])
        v=op("Transpose",[op("Reshape",[node.input[2],shape],"v")],"vt",perm=[0,2,1,3])
        scores=op("Mul",[op("MatMul",[q,k],"qk"),scale],"scores")
        probabilities=op("Softmax",[scores],"probabilities",axis=-1)
        context=op("Transpose",[op("MatMul",[probabilities,v],"context")],"context_t",perm=[0,2,1,3])
        nodes.append(helper.make_node("Reshape",[context,outshape],list(node.output),name=stem+"_result"))
    del graph.node[:]
    graph.node.extend(nodes)


def to_half(model):
    """Convert every FP32 value of a specialized component to FP16, keeping FP32 inputs and outputs."""
    graph=model.graph
    FLOAT,HALF=onnx.TensorProto.FLOAT,onnx.TensorProto.FLOAT16
    def half(tensor):
        tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16),tensor.name))
    for tensor in graph.initializer:
        if tensor.data_type==FLOAT:
            half(tensor)
    for node in graph.node:
        for attr in node.attribute:
            if attr.type==onnx.AttributeProto.GRAPH:
                raise NotImplementedError("colmodernvbert FP16 conversion requires a specialized component")
            if node.op_type=="Cast" and attr.name=="to" and attr.i==FLOAT:
                attr.i=HALF
            if attr.name=="value" and attr.type==onnx.AttributeProto.TENSOR and attr.t.data_type==FLOAT:
                half(attr.t)
        if node.op_type=="ConstantOfShape" and not node.attribute:
            raise NotImplementedError("colmodernvbert FP16 conversion requires typed constants")
    first,last=[],[]
    for value in graph.input:
        if value.type.tensor_type.elem_type==FLOAT:
            for node in graph.node:
                node.input[:]=[value.name+"_half" if name==value.name else name for name in node.input]
            first.append(helper.make_node("Cast",[value.name],[value.name+"_half"],name=value.name+"_half",to=HALF))
    for value in graph.output:
        if value.type.tensor_type.elem_type==FLOAT:
            for node in graph.node:
                node.output[:]=[value.name+"_half" if name==value.name else name for name in node.output]
                node.input[:]=[value.name+"_half" if name==value.name else name for name in node.input]
            last.append(helper.make_node("Cast",[value.name+"_half"],[value.name],name=value.name+"_float",to=FLOAT))
    nodes=first+list(graph.node)+last
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    return model


def specialize(source,mode,document_ids):
    if mode not in ("query","image"):
        raise ValueError("unknown colmodernvbert component")
    model=copy.deepcopy(source)
    nodes=[]
    branches=0
    for node in model.graph.node:
        if node.op_type!="If":
            nodes.append(node)
            continue
        branches+=1
        branch=next(a.g for a in node.attribute if a.name==("then_branch" if mode=="image" else "else_branch"))
        model.graph.initializer.extend(branch.initializer)
        for inner in branch.node:
            if inner.op_type=="NonZero":
                # The image component accepts sixteen RGB tiles plus their
                # global view. UInt8 normalization never creates a blank tile.
                indices=np.arange(17,dtype=np.int64).reshape(1,17)
                nodes.append(helper.make_node("Constant",[],list(inner.output),value=numpy_helper.from_array(indices)))
            else:
                nodes.append(inner)
        nodes.append(helper.make_node("Identity",[branch.output[0].name],list(node.output)))
    if branches!=1:
        raise ValueError("colmodernvbert requires one publisher image-encoding branch")
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    if mode=="query":
        # The native backend transports bounded vocabulary ordinals as int32.
        # Restore the publisher's integer type inside the mathematical graph.
        for name in ("input_ids","attention_mask"):
            converted=name+"_publisher_int64"
            for node in model.graph.node:
                for index,value in enumerate(node.input):
                    if value==name:
                        node.input[index]=converted
            model.graph.node.insert(0,helper.make_node("Cast",[name],[converted],to=onnx.TensorProto.INT64))
            next(value for value in model.graph.input if value.name==name).type.tensor_type.elem_type=onnx.TensorProto.INT32
    if mode=="image":
        ids=np.array([document_ids],dtype=np.int64)
        for name,value in (("input_ids",ids),("attention_mask",np.ones_like(ids))):
            model.graph.initializer.append(numpy_helper.from_array(value,name))
        inputs=["pixel_values"]
    else:
        model.graph.initializer.append(numpy_helper.from_array(np.zeros((1,1,3,512,512),dtype=np.float32),"pixel_values"))
        inputs=["input_ids","attention_mask"]
    keep=[value for value in model.graph.input if value.name in inputs]
    del model.graph.input[:]
    model.graph.input.extend(keep)
    return onnx.utils.Extractor(model).extract_model(inputs,["embeddings"])


def build_plan(source,mode,document_ids,directory: Path,verbose=False,precision="fp32"):
    import tensorrt as trt
    if precision not in ("fp16","fp32"):
        raise NotImplementedError("colmodernvbert builds fp16 or fp32")
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"component.onnx"
    component=specialize(source,mode,document_ids)
    onnx.save(to_half(component) if precision=="fp16" else component,path)
    logger=trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder=trt.Builder(logger)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser=trt.OnnxParser(network,logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("colmodernvbert import failed: "+"\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config()
    config.builder_optimization_level=3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile=builder.create_optimization_profile()
    if mode=="query":
        for name in ("input_ids","attention_mask"):
            profile.set_shape(name,(1,1),(1,32),(1,512))
    else:
        profile.set_shape("pixel_values",(1,17,3,512,512),(1,17,3,512,512),(1,17,3,512,512))
    config.add_optimization_profile(profile)
    plan=builder.build_serialized_network(network,config)
    if plan is None:
        raise RuntimeError("colmodernvbert TensorRT build failed")
    return bytes(plan)
