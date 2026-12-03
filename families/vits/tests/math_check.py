# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare complete VITS stages with the unmodified upstream implementation."""


def check_vits_stages(tmp_path):
    import torch
    import tensorrt as trt
    from transformers import VitsConfig, VitsModel
    from families.vits import model as owned

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2199)
    config = VitsConfig(
        hidden_size=8,
        ffn_dim=16,
        flow_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        window_size=2,
        duration_predictor_num_flows=2,
        duration_predictor_flow_bins=4,
        depth_separable_num_layers=2,
        prior_encoder_num_flows=2,
        prior_encoder_num_wavenet_layers=2,
        posterior_encoder_num_wavenet_layers=2,
        upsample_initial_channel=16,
        upsample_rates=[2, 2],
        upsample_kernel_sizes=[4, 4],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3]],
        wavenet_kernel_size=3,
        attn_implementation="eager",
    )
    model = VitsModel(config).eval()
    checkpoint = tmp_path / "tiny-checkpoint"
    model.save_pretrained(checkpoint)
    weights = owned.load_weights(checkpoint)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def make(mode):
        plan = owned.compile_engine(config.to_dict(), weights, 16, mode)
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, source):
        engine, context = pair
        tensors = {name: value.contiguous().cuda() for name, value in source.items()}
        for name, value in tensors.items():
            if -1 in tuple(engine.get_tensor_shape(name)):
                assert context.set_input_shape(name, tuple(value.shape))
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(context.get_tensor_shape(name)), device="cuda")
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name: value.cpu() for name, value in outputs.items()}

    with torch.inference_mode():
        conditioning = make("conditioning")
        for count in (3, 7, 15):
            ids = torch.arange(1, count + 1).reshape(1, count)
            mask = torch.ones(1, 1, count)
            encoded = model.text_encoder(
                ids, mask.transpose(1, 2), attention_mask=torch.ones_like(ids)
            )
            hidden = encoded.last_hidden_state.transpose(1, 2)
            torch.manual_seed(412)
            noise = torch.randn(1, 2, count)
            torch.manual_seed(412)
            durations = model.duration_predictor(
                hidden, mask, reverse=True, noise_scale=model.noise_scale_duration
            )
            padded_ids = torch.zeros(1, 16, dtype=torch.int32)
            padded_ids[:, :count] = ids
            padded_mask = torch.zeros(1, 1, 16)
            padded_mask[..., :count] = 1
            padded_noise = torch.zeros(1, 2, 16)
            padded_noise[..., :count] = noise
            actual = run(
                conditioning,
                {
                    "input_ids": padded_ids,
                    "input_mask": padded_mask,
                    "duration_noise": padded_noise,
                },
            )
            for name, reference in (
                ("hidden", hidden),
                ("prior_means", encoded.prior_means.transpose(1, 2)),
                ("prior_logs", encoded.prior_log_variances.transpose(1, 2)),
                ("log_duration", durations),
            ):
                delta = float((actual[name][..., :count] - reference).abs().max())
                print("conditioning", count, name, delta, flush=True)
                torch.testing.assert_close(
                    actual[name][..., :count], reference, rtol=5e-5, atol=5e-5
                )
            torch.testing.assert_close(
                actual["durations"][..., :count], torch.ceil(torch.exp(durations)), rtol=0, atol=0
            )
        # At 32 the old upper-knot epsilon rounds away in float32.
        spline_config = dict(config.to_dict(), duration_predictor_tail_bound=32.0)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        options = builder.create_builder_config()
        options.clear_flag(trt.BuilderFlag.TF32)
        spline = owned.Graph(network, spline_config, {}, 5)
        inputs = network.add_input("inputs", trt.float32, (1, 1, 5))
        parameters = network.add_input("parameters", trt.float32, (1, 11, 5))
        spline.output(spline.spline_inverse(inputs, parameters), "result")
        plan = builder.build_serialized_network(network, options)
        assert plan is not None
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        endpoints = torch.tensor([[[-33.0, -32.0, 0.0, 32.0, 33.0]]])
        result = run(
            (engine, engine.create_execution_context()),
            {"inputs": endpoints, "parameters": torch.zeros(1, 11, 5)},
        )
        torch.testing.assert_close(result["result"], endpoints, rtol=0, atol=0)

        synthesis = make("synthesis")
        for count in (1, 3, 13, 26, 1024):
            torch.manual_seed(417)
            means = torch.randn(1, 8, count)
            logs = torch.randn(1, 8, count) * 0.15
            noise = torch.randn(1, 8, count)
            mask = torch.ones(1, 1, count)
            prior = means + noise * torch.exp(logs) * model.noise_scale
            spectrogram = model.flow(prior, mask, reverse=True) * mask
            waveform = model.decoder(spectrogram)
            actual = run(
                synthesis, {"means": means, "logs": logs, "noise": noise, "output_mask": mask}
            )
            for name, reference in (("spectrogram", spectrogram), ("waveform", waveform)):
                print(
                    "synthesis",
                    count,
                    name,
                    float((actual[name] - reference).abs().max()),
                    flush=True,
                )
                torch.testing.assert_close(actual[name], reference, rtol=5e-5, atol=5e-5)
    print("VITS conditioning and dynamic synthesis boundaries passed at 5e-5", flush=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    check_vits_stages(Path(sys.argv[1]))
