# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the attention lowering and the FP16 conversion against ONNX Runtime."""
import numpy as np
import pytest


@pytest.mark.parametrize("query_length,key_length", [(3,3),(7,9)])
def test_attention_lowering_preserves_operator_math(query_length,key_length):
    onnx=pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    from families.colmodernvbert.graph import lower_operators
    helper=onnx.helper
    inputs=[helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[2,length,768])
        for name,length in (("q",query_length),("k",key_length),("v",key_length))]
    output=helper.make_tensor_value_info("result",onnx.TensorProto.FLOAT,[2,query_length,768])
    node=helper.make_node("MultiHeadAttention",["q","k","v"],["result"],name="vision_attention",
        domain="com.microsoft",num_heads=12,scale=0.125)
    model=helper.make_model(helper.make_graph([node],"attention",inputs,[output]),
        opset_imports=[helper.make_opsetid("",18),helper.make_opsetid("com.microsoft",1)],ir_version=9)
    random=np.random.default_rng(19)
    values={name:random.standard_normal((2,length,768)).astype(np.float32)
        for name,length in (("q",query_length),("k",key_length),("v",key_length))}
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    expected=ort.InferenceSession(model.SerializeToString(),sess_options=options,providers=["CPUExecutionProvider"]).run(None,values)[0]
    lower_operators(model.graph)
    onnx.checker.check_model(model)
    actual=ort.InferenceSession(model.SerializeToString(),sess_options=options,providers=["CPUExecutionProvider"]).run(None,values)[0]
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)


def test_fp16_conversion_keeps_float32_boundaries():
    onnx=pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    from families.colmodernvbert.graph import to_half
    helper,numpy_helper=onnx.helper,onnx.numpy_helper
    random=np.random.default_rng(23)
    weight=random.standard_normal((16,8)).astype(np.float32)
    nodes=[helper.make_node("MatMul",["x","weight"],["projected"]),
        helper.make_node("Constant",[],["offset"],value=numpy_helper.from_array(np.array(0.5,dtype=np.float32))),
        helper.make_node("Add",["projected","offset"],["shifted"]),
        helper.make_node("Cast",["count"],["count_float"],to=onnx.TensorProto.FLOAT),
        helper.make_node("Mul",["shifted","count_float"],["scaled"]),
        helper.make_node("Softmax",["scaled"],["result"],axis=-1)]
    graph=helper.make_graph(nodes,"half",
        [helper.make_tensor_value_info("x",onnx.TensorProto.FLOAT,[2,16]),
         helper.make_tensor_value_info("count",onnx.TensorProto.INT32,[1])],
        [helper.make_tensor_value_info("result",onnx.TensorProto.FLOAT,[2,8])],
        [numpy_helper.from_array(weight,"weight")])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",20)],ir_version=10)
    values={"x":random.standard_normal((2,16)).astype(np.float32),"count":np.array([3],dtype=np.int32)}
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    expected=ort.InferenceSession(model.SerializeToString(),sess_options=options,providers=["CPUExecutionProvider"]).run(None,values)[0]
    to_half(model)
    onnx.checker.check_model(model,full_check=True)
    assert model.graph.initializer[0].data_type==onnx.TensorProto.FLOAT16
    assert all(node.attribute[0].i==onnx.TensorProto.FLOAT16 for node in model.graph.node[1:-1] if node.op_type=="Cast")
    actual=ort.InferenceSession(model.SerializeToString(),sess_options=options,providers=["CPUExecutionProvider"]).run(None,values)[0]
    assert actual.dtype==np.float32
    np.testing.assert_allclose(actual,expected,atol=2e-3,rtol=0)
