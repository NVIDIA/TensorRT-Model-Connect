# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare standard attention lowering with the publisher's ONNX operator."""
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
