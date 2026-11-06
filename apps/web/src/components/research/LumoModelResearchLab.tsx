"use client";

import React, { useState } from "react";
import { lumoFetch } from "@lumo/api-client";

interface ArchitectureReport {
  model_name: string;
  head_dim: number;
  gqa_group_ratio: number;
  parameter_breakdown: {
    embedding_params: number;
    per_layer_gqa_params: number;
    per_layer_swiglu_params: number;
    total_transformer_blocks_params: number;
    lm_head_params: number;
    total_parameters: number;
  };
  qlora_summary: {
    base_parameters: number;
    trainable_lora_parameters: number;
    trainable_percentage: number;
    quantization_bits: number;
    estimated_vram_gb: number;
  };
}

interface DPOStepPoint {
  step: number;
  dpo_loss: number;
  reward_margin: number;
  learning_rate: number;
}

interface BenchmarkReport {
  model_name: string;
  perplexity_wikitext2: number;
  mmlu_5shot_accuracy: number;
  gsm8k_cot_accuracy: number;
  humaneval_pass_at_1: number;
  mt_bench_score: number;
  aggregate_lumo_index: number;
}

export const LumoModelResearchLab: React.FC = () => {
  const [modelName, setModelName] = useState("LUMO-1-7B-Instruct-DPO");
  const [hiddenSize, setHiddenSize] = useState(4096);
  const [intermediateSize, setIntermediateSize] = useState(14336);
  const [numLayers, setNumLayers] = useState(32);
  const [numHeads, setNumHeads] = useState(32);
  const [numKvHeads, setNumKvHeads] = useState(8);

  const [loraR, setLoraR] = useState(16);
  const [dpoBeta, setDpoBeta] = useState(0.1);

  const [archReport, setArchReport] = useState<ArchitectureReport | null>(null);
  const [dpoCurve, setDpoCurve] = useState<DPOStepPoint[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkReport | null>(null);
  const [loading, setLoading] = useState(false);

  const handleRunFullResearchAnalysis = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);

    try {
      const [archRes, alignRes, benchRes] = await Promise.all([
        lumoFetch("/api/v1/research/architecture/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_name: modelName,
            hidden_size: hiddenSize,
            intermediate_size: intermediateSize,
            num_hidden_layers: numLayers,
            num_attention_heads: numHeads,
            num_key_value_heads: numKvHeads,
          }),
        }),
        lumoFetch("/api/v1/research/alignment/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            lora_r: loraR,
            lora_alpha: loraR * 2,
            dpo_beta: dpoBeta,
            num_steps: 10,
          }),
        }),
        lumoFetch("/api/v1/research/benchmarks/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_name: modelName,
            hidden_size: hiddenSize,
            num_layers: numLayers,
            dpo_aligned: true,
          }),
        }),
      ]);

      if (archRes.ok) setArchReport(await archRes.json());
      if (alignRes.ok) {
        const alignData = await alignRes.json();
        setDpoCurve(alignData.trajectory || []);
      }
      if (benchRes.ok) setBenchmarks(await benchRes.json());
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 p-8 text-zinc-100">
      <div className="mx-auto max-w-7xl space-y-8">
        <header className="border-b border-zinc-800 pb-4">
          <h1 className="text-lg font-semibold text-white">
            LUMO Original Model Research Lab (Phase 14)
          </h1>
          <p className="text-xs text-zinc-400">
            Custom GQA + RoPE + SwiGLU + RMSNorm Transformer Designer, 4-Bit NF4 QLoRA/DPO Trainer &amp; Evaluation Harness
          </p>
        </header>

        <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
          <form onSubmit={handleRunFullResearchAnalysis} className="grid grid-cols-2 gap-4 md:grid-cols-5">
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Checkpoint Name</label>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Hidden Size (d_model)</label>
              <input
                type="number"
                value={hiddenSize}
                onChange={(e) => setHiddenSize(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">SwiGLU Intermediate Size</label>
              <input
                type="number"
                value={intermediateSize}
                onChange={(e) => setIntermediateSize(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Transformer Layers</label>
              <input
                type="number"
                value={numLayers}
                onChange={(e) => setNumLayers(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Query Attention Heads</label>
              <input
                type="number"
                value={numHeads}
                onChange={(e) => setNumHeads(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">GQA Key/Value Heads</label>
              <input
                type="number"
                value={numKvHeads}
                onChange={(e) => setNumKvHeads(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">QLoRA Rank (r)</label>
              <input
                type="number"
                value={loraR}
                onChange={(e) => setLoraR(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">DPO Beta (&beta;)</label>
              <input
                type="number"
                step={0.05}
                min={0.01}
                max={1.0}
                value={dpoBeta}
                onChange={(e) => setDpoBeta(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
            </div>
            <div className="flex items-end md:col-span-2">
              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-xl bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                {loading ? "Computing..." : "Inspect & Run Benchmarks"}
              </button>
            </div>
          </form>
        </section>

        {archReport && (
          <section className="grid grid-cols-1 gap-6 md:grid-cols-2">
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
              <h2 className="mb-3 text-sm font-semibold text-white">
                LUMO Transformer Parameter Breakdown
              </h2>
              <div className="space-y-2 font-mono text-xs">
                <div className="flex justify-between">
                  <span className="text-zinc-400">Total Parameters:</span>
                  <span className="font-bold text-indigo-400">
                    {(archReport.parameter_breakdown.total_parameters / 1e9).toFixed(2)}B (
                    {archReport.parameter_breakdown.total_parameters.toLocaleString()})
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-400">GQA Group Ratio / Head Dim:</span>
                  <span className="text-white">
                    {archReport.gqa_group_ratio}:1 ({archReport.head_dim}-d heads)
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-400">Per-Layer GQA Params:</span>
                  <span className="text-zinc-200">
                    {archReport.parameter_breakdown.per_layer_gqa_params.toLocaleString()}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-400">Per-Layer SwiGLU Params:</span>
                  <span className="text-zinc-200">
                    {archReport.parameter_breakdown.per_layer_swiglu_params.toLocaleString()}
                  </span>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
              <h2 className="mb-3 text-sm font-semibold text-white">
                4-Bit NF4 QLoRA &amp; VRAM Footprint
              </h2>
              <div className="space-y-2 font-mono text-xs">
                <div className="flex justify-between">
                  <span className="text-zinc-400">Trainable LoRA Parameters:</span>
                  <span className="font-bold text-emerald-400">
                    {archReport.qlora_summary.trainable_lora_parameters.toLocaleString()} (
                    {archReport.qlora_summary.trainable_percentage}%)
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-zinc-400">Estimated Training VRAM (4-bit NF4):</span>
                  <span className="text-white">{archReport.qlora_summary.estimated_vram_gb} GB</span>
                </div>
              </div>
            </div>
          </section>
        )}

        <section className="grid grid-cols-1 gap-6 md:grid-cols-2">
          {benchmarks && (
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
              <h2 className="mb-4 text-sm font-semibold text-white">
                Evaluation Benchmark Suite ({benchmarks.model_name})
              </h2>
              <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
                  <div className="text-zinc-400">WikiText-2 Perplexity</div>
                  <div className="mt-1 text-lg font-bold text-emerald-400">
                    {benchmarks.perplexity_wikitext2}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
                  <div className="text-zinc-400">MMLU (5-Shot)</div>
                  <div className="mt-1 text-lg font-bold text-white">
                    {benchmarks.mmlu_5shot_accuracy}%
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
                  <div className="text-zinc-400">GSM8K Math (CoT)</div>
                  <div className="mt-1 text-lg font-bold text-white">
                    {benchmarks.gsm8k_cot_accuracy}%
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
                  <div className="text-zinc-400">HumanEval (pass@1)</div>
                  <div className="mt-1 text-lg font-bold text-indigo-400">
                    {benchmarks.humaneval_pass_at_1}%
                  </div>
                </div>
              </div>
            </div>
          )}

          {dpoCurve.length > 0 && (
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
              <h2 className="mb-3 text-sm font-semibold text-white">
                DPO Preference Alignment Trajectory
              </h2>
              <div className="max-h-56 overflow-y-auto font-mono text-xs">
                <table className="w-full text-left">
                  <thead className="border-b border-zinc-800 text-zinc-400">
                    <tr>
                      <th className="py-1.5">Step</th>
                      <th className="py-1.5">DPO Loss</th>
                      <th className="py-1.5">Reward Margin</th>
                      <th className="py-1.5 text-right">LR</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/60">
                    {dpoCurve.map((pt) => (
                      <tr key={pt.step}>
                        <td className="py-1.5 text-zinc-300">#{pt.step}</td>
                        <td className="py-1.5 text-amber-300">{pt.dpo_loss.toFixed(4)}</td>
                        <td className="py-1.5 text-emerald-400">+{pt.reward_margin.toFixed(4)}</td>
                        <td className="py-1.5 text-right text-zinc-500">{pt.learning_rate}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
