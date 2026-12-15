import React from 'react';
import type { ModelPrediction } from '../types/api';
import { ActionBadge } from './ActionBadge';
import { SeverityMeter } from './SeverityMeter';
import { Cpu, Zap, Ban } from 'lucide-react';

interface OverviewComparisonProps {
  models: Record<string, ModelPrediction>;
  headlineModelId: string;
}

const LABELS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate'];

export const OverviewComparison: React.FC<OverviewComparisonProps> = ({
  models,
  headlineModelId,
}) => {
  const modelKeys = ['3_distilroberta', '2b_bigru_attn_v2', '1_tfidf_lr', 'detoxify'];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between pb-3 border-b border-white/[0.08]">
        <div>
          <h3 className="text-sm font-semibold text-white tracking-tight">
            Multi-Model Comparative Decision Matrix
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Side-by-side evaluation across all 4 architectures under their individual calibrated thresholds.
          </p>
        </div>
      </div>

      {/* Grid of Model Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {modelKeys.map((mId) => {
          const m = models[mId];
          const isHeadline = mId === headlineModelId;
          const isAvailable = m?.available ?? false;

          return (
            <div
              key={mId}
              className={`p-4 rounded-xl border flex flex-col justify-between transition-all ${
                isHeadline
                  ? 'bg-[#0f1422] border-blue-500/40 shadow-sm'
                  : 'bg-[#0c0f17] border-white/[0.06] hover:border-white/[0.12]'
              }`}
            >
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-white/[0.06] text-slate-400 font-medium">
                    {mId.split('_')[0]}
                  </span>
                  {isHeadline && (
                    <span className="text-[10px] font-semibold text-blue-400 bg-blue-500/10 border border-blue-500/25 px-2 py-0.5 rounded-full flex items-center gap-1">
                      <span className="w-1.5 h-1.5 rounded-full bg-blue-400" />
                      Serving Default
                    </span>
                  )}
                  {mId === 'detoxify' && (
                    <span className="text-[10px] font-medium text-purple-400 bg-purple-500/10 border border-purple-500/20 px-1.5 py-0.5 rounded">
                      External Baseline
                    </span>
                  )}
                </div>

                <h4 className="font-semibold text-sm text-white mb-0.5 tracking-tight">
                  {m?.model_name || mId}
                </h4>
                <p className="text-[11px] text-slate-400 mb-3">{m?.role || 'Inference Model'}</p>

                {isAvailable && m ? (
                  <div className="space-y-3 pt-2 border-t border-white/[0.06]">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-slate-400">Verdict:</span>
                      <ActionBadge action={m.action} size="sm" />
                    </div>

                    <SeverityMeter severity={m.severity} size="sm" />

                    {/* Fired Categories Badges */}
                    <div className="pt-1">
                      <span className="text-[10px] uppercase font-mono tracking-wider text-slate-500 block mb-1">
                        Active Triggers:
                      </span>
                      <div className="flex flex-wrap gap-1">
                        {LABELS.filter((lbl) => m.per_label_flags[lbl]).length > 0 ? (
                          LABELS.filter((lbl) => m.per_label_flags[lbl]).map((lbl) => (
                            <span
                              key={lbl}
                              className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-rose-500/10 text-rose-300 border border-rose-500/25 capitalize"
                            >
                              {lbl.replace('_', ' ')}
                            </span>
                          ))
                        ) : (
                          <span className="text-[11px] text-slate-500 italic">No categories flagged</span>
                        )}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="py-6 text-center text-xs text-slate-500 space-y-1">
                    <Ban size={20} className="mx-auto text-slate-600 mb-1" />
                    <span>Model Unavailable</span>
                  </div>
                )}
              </div>

              {/* Hardware & Latency Footer */}
              {isAvailable && m && (
                <div className="mt-4 pt-2.5 border-t border-white/[0.06] flex items-center justify-between text-[11px] text-slate-400 font-mono">
                  <span className="flex items-center gap-1">
                    <Cpu size={12} className="text-slate-400" />
                    {m.device.toUpperCase()}
                  </span>
                  <span className="flex items-center gap-1 text-slate-300">
                    <Zap size={12} className="text-amber-400" />
                    {m.execution_time_ms.toFixed(1)} ms
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
