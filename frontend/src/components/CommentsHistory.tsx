import React, { useState } from 'react';
import type { CommentRecord } from '../types/api';
import { ActionBadge } from './ActionBadge';
import { SeverityMeter } from './SeverityMeter';
import { CensoredText } from './CensoredText';
import {
  Clock,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
  ShieldAlert,
  Filter,
  Trash2,
  Loader2,
  Layers,
} from 'lucide-react';

interface CommentsHistoryProps {
  comments: CommentRecord[];
  total: number;
  currentPage: number;
  totalPages: number;
  activeFilter: string;
  onPageChange: (page: number) => void;
  onFilterChange: (action: string) => void;
  onDeleteComment?: (id: string) => Promise<void>;
  globalCensor: boolean;
  isLoading: boolean;
}

const VIEW_MODEL_OPTIONS = [
  { id: '3_distilroberta', label: 'Model 3: DistilRoBERTa', short: 'DistilRoBERTa', tag: 'Serving' },
  { id: '2b_bigru_attn_v2', label: 'Model 2b: BiGRU v2', short: 'BiGRU v2', tag: 'RNN' },
  { id: '1_tfidf_lr', label: 'Model 1: TF-IDF + LR', short: 'TF-IDF', tag: 'Linear' },
  { id: 'detoxify', label: 'Detoxify', short: 'Detoxify', tag: 'Baseline' },
];

export const CommentsHistory: React.FC<CommentsHistoryProps> = ({
  comments,
  total,
  currentPage,
  totalPages,
  activeFilter,
  onPageChange,
  onFilterChange,
  onDeleteComment,
  globalCensor,
  isLoading,
}) => {
  const [selectedViewModel, setSelectedViewModel] = useState<string>('3_distilroberta');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [revealedOrange, setRevealedOrange] = useState<Record<string, boolean>>({});
  const [revealedRed, setRevealedRed] = useState<Record<string, boolean>>({});

  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleDelete = async (id: string) => {
    if (!onDeleteComment) return;
    setDeletingId(id);
    try {
      await onDeleteComment(id);
      setConfirmDeleteId(null);
    } catch (err: any) {
      alert(err.message || 'Failed to delete comment.');
    } finally {
      setDeletingId(null);
    }
  };

  const toggleExpand = (id: string) => {
    setExpandedId((prev) => (prev === id ? null : id));
  };

  const toggleOrangeView = (id: string) => {
    setRevealedOrange((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const toggleRedView = (id: string) => {
    setRevealedRed((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const filterOptions = [
    { label: 'All Actions', value: 'all' },
    { label: 'Remove', value: 'Remove' },
    { label: 'Hide with warning', value: 'Hide with warning' },
    { label: 'Flag for review', value: 'Flag for review' },
    { label: 'Allow', value: 'Allow' },
  ];

  return (
    <div className="space-y-4">
      {/* Header and Filter Toolbar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
        <div>
          <h3 className="text-sm font-semibold text-white tracking-tight flex items-center gap-2">
            Moderation Audit History
            <span className="text-[11px] font-mono font-medium text-slate-400 bg-white/[0.05] px-2 py-0.5 rounded border border-white/[0.08]">
              {total} logged
            </span>
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Chronological audit log persisted to MongoDB Atlas.
          </p>
        </div>

        {/* Action Filter Badges */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 sm:pb-0">
          <Filter size={13} className="text-slate-500 mr-1 shrink-0" />
          {filterOptions.map((opt) => (
            <button
              key={opt.value}
              onClick={() => onFilterChange(opt.value)}
              className={`text-xs px-2.5 py-1 rounded-md border transition-all whitespace-nowrap cursor-pointer font-medium ${
                activeFilter === opt.value
                  ? 'bg-white/[0.12] text-white border-white/[0.20] shadow-sm'
                  : 'bg-[#090c13] text-slate-400 border-white/[0.06] hover:text-slate-200 hover:bg-white/[0.04]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Perspective Model Selector Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 p-3 rounded-lg bg-[#090c13] border border-white/[0.07]">
        <div className="flex items-center gap-2 text-xs text-slate-300 font-medium">
          <Layers size={14} className="text-blue-400" />
          <span>Perspective Architecture:</span>
          <span className="text-[11px] text-slate-500 font-normal hidden md:inline">
            (Evaluate each model's independent verdict)
          </span>
        </div>

        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 sm:pb-0">
          {VIEW_MODEL_OPTIONS.map((opt) => {
            const isSelected = selectedViewModel === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => setSelectedViewModel(opt.id)}
                className={`flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-md border transition-all cursor-pointer whitespace-nowrap font-medium ${
                  isSelected
                    ? 'bg-blue-600/20 text-blue-300 border-blue-500/40 shadow-sm'
                    : 'bg-[#07090e] text-slate-400 border-white/[0.06] hover:text-slate-200 hover:bg-white/[0.04]'
                }`}
              >
                <span>{opt.short}</span>
                <span
                  className={`text-[9px] px-1 py-0.2 rounded font-mono ${
                    isSelected
                      ? 'bg-blue-500/25 text-blue-200'
                      : 'bg-white/[0.06] text-slate-500'
                  }`}
                >
                  {opt.tag}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* History Items List */}
      {comments.length === 0 ? (
        <div className="text-center py-12 rounded-xl border border-white/[0.06] bg-[#0c0f17] text-slate-400 text-sm">
          {isLoading ? 'Loading comments audit history...' : 'No comments found matching this filter.'}
        </div>
      ) : (
        <div className="space-y-2.5">
          {comments.map((item) => {
            const modelData = item.models?.[selectedViewModel];
            const activeVerdict = modelData || item.headline || {
              action: 'Allow',
              action_color: 'green',
              severity: { score: 0.0, band: 'Low' },
              reasoning: ['All probabilities below calibrated threshold.'],
              model_name: selectedViewModel,
            };

            const actionNorm = (activeVerdict.action || '').toLowerCase();
            const isRed = actionNorm.includes('remove') || actionNorm.includes('red');
            const isOrange = actionNorm.includes('hide') || actionNorm.includes('orange');
            const isExpanded = expandedId === item.id;
            const isOrangeRevealed = !!revealedOrange[item.id];
            const isRedRevealed = !!revealedRed[item.id];

            // Border accent
            let borderStyle = 'border-white/[0.06] hover:border-white/[0.14]';
            let leftAccent = 'border-l-4 border-l-emerald-500/80';
            if (isRed) {
              borderStyle = 'border-rose-500/20 bg-rose-950/[0.06]';
              leftAccent = 'border-l-4 border-l-rose-500';
            } else if (isOrange) {
              borderStyle = 'border-orange-500/20 bg-orange-950/[0.06]';
              leftAccent = 'border-l-4 border-l-orange-500';
            } else if (actionNorm.includes('flag')) {
              borderStyle = 'border-amber-500/20 bg-amber-950/[0.06]';
              leftAccent = 'border-l-4 border-l-amber-500';
            }

            return (
              <div
                key={item.id}
                className={`rounded-xl border bg-[#0c0f17] transition-all overflow-hidden ${borderStyle} ${leftAccent}`}
              >
                {/* Main Card Header / Summary Row */}
                <div className="p-4 flex flex-col md:flex-row md:items-center justify-between gap-3">
                  <div className="flex-1 min-w-0 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div className="flex flex-wrap items-center gap-2">
                        <ActionBadge action={activeVerdict.action} size="sm" />
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-white/[0.05] text-slate-300 border border-white/[0.08] font-medium">
                          {activeVerdict.model_name || selectedViewModel}
                        </span>
                        <span className="flex items-center gap-1 font-mono text-slate-500 text-[11px]">
                          <Clock size={11} />
                          {new Date(item.timestamp).toLocaleString()}
                        </span>
                        <span className="text-[11px] text-slate-500 font-mono">
                          ID: {item.id}
                        </span>
                      </div>

                      {/* Delete comment action */}
                      {onDeleteComment && (
                        <div className="flex items-center gap-1">
                          {confirmDeleteId === item.id ? (
                            <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-rose-950/60 border border-rose-500/40 text-[11px]">
                              <span className="text-rose-300 font-medium">Delete permanently?</span>
                              <button
                                type="button"
                                disabled={deletingId === item.id}
                                onClick={() => handleDelete(item.id)}
                                className="px-2 py-0.5 rounded bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white font-medium text-[10px] transition-colors flex items-center gap-1 cursor-pointer"
                              >
                                {deletingId === item.id ? (
                                  <>
                                    <Loader2 size={10} className="animate-spin" />
                                    <span>Deleting...</span>
                                  </>
                                ) : (
                                  <span>Yes</span>
                                )}
                              </button>
                              <button
                                type="button"
                                disabled={deletingId === item.id}
                                onClick={() => setConfirmDeleteId(null)}
                                className="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[10px] transition-colors cursor-pointer"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(item.id)}
                              title="Permanently delete comment from MongoDB"
                              className="flex items-center gap-1 text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 px-2 py-0.5 rounded border border-white/[0.06] hover:border-rose-500/30 transition-all text-[11px] cursor-pointer"
                            >
                              <Trash2 size={11} />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Text Rendering */}
                    <div className="text-sm text-slate-200">
                      {isRed ? (
                        <div className="p-3 rounded-lg bg-rose-500/[0.07] border border-rose-500/20 text-rose-300 text-xs space-y-1.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex items-center gap-1.5 font-medium text-rose-400">
                              <ShieldAlert size={14} /> Removed by policy
                            </span>
                            <button
                              type="button"
                              onClick={() => toggleRedView(item.id)}
                              className="text-[11px] text-rose-400 hover:underline cursor-pointer"
                            >
                              {isRedRevealed ? 'Hide text' : 'Show original text (moderator view)'}
                            </button>
                          </div>
                          <p className="text-[11px] text-slate-400">
                            {activeVerdict.reasoning?.[0] || 'Violates moderation threshold.'}
                          </p>
                          {isRedRevealed && (
                            <div className="mt-2 pt-2 border-t border-rose-500/20 text-slate-200 font-mono text-xs">
                              <CensoredText
                                segments={item.censored_segments}
                                originalText={item.original_text}
                                globalCensor={globalCensor}
                              />
                            </div>
                          )}
                        </div>
                      ) : isOrange ? (
                        <div className="p-3 rounded-lg bg-orange-500/[0.07] border border-orange-500/20 text-orange-300 text-xs space-y-1.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex items-center gap-1.5 font-medium text-orange-400">
                              <AlertTriangle size={14} /> Content hidden with warning
                            </span>
                            <button
                              type="button"
                              onClick={() => toggleOrangeView(item.id)}
                              className="px-2 py-0.5 rounded bg-orange-500/15 border border-orange-500/25 text-orange-300 hover:bg-orange-500/25 text-xs font-medium cursor-pointer"
                            >
                              {isOrangeRevealed ? 'Hide' : 'Reveal comment'}
                            </button>
                          </div>
                          {isOrangeRevealed && (
                            <div className="mt-2 pt-2 border-t border-orange-500/20 text-slate-200 text-sm">
                              <CensoredText
                                segments={item.censored_segments}
                                originalText={item.original_text}
                                globalCensor={globalCensor}
                              />
                            </div>
                          )}
                        </div>
                      ) : (
                        <div className="line-clamp-3">
                          <CensoredText
                            segments={item.censored_segments}
                            originalText={item.original_text}
                            globalCensor={globalCensor}
                          />
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right side: Severity score & Expand Toggle */}
                  <div className="flex md:flex-col items-center md:items-end justify-between gap-3 shrink-0">
                    <div className="w-28 sm:w-32">
                      <SeverityMeter severity={activeVerdict.severity || { score: 0.0, band: 'Low' }} size="sm" />
                    </div>

                    <button
                      type="button"
                      onClick={() => toggleExpand(item.id)}
                      className="flex items-center gap-1 text-xs text-slate-400 hover:text-white bg-white/[0.04] px-2.5 py-1 rounded-md border border-white/[0.08] hover:border-white/[0.16] transition-colors cursor-pointer font-medium"
                    >
                      <span>{isExpanded ? 'Collapse' : 'Inspect'}</span>
                      {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                    </button>
                  </div>
                </div>

                {/* Expanded Per-Model Breakdown Drawer */}
                {isExpanded && (
                  <div className="p-4 bg-[#07090e] border-t border-white/[0.06] space-y-4">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider font-mono">
                        Architecture Comparison (Click to Switch Perspective):
                      </span>
                      <span className="text-[11px] text-slate-500 font-mono">
                        Active View: {activeVerdict.model_name || selectedViewModel}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                      {['3_distilroberta', '2b_bigru_attn_v2', '1_tfidf_lr', 'detoxify'].map((mId) => {
                        const m = item.models?.[mId];
                        if (!m) return null;
                        const isCurrentPerspective = selectedViewModel === mId;

                        return (
                          <div
                            key={mId}
                            onClick={() => setSelectedViewModel(mId)}
                            className={`p-3 rounded-lg border text-xs space-y-2 cursor-pointer transition-all ${
                              isCurrentPerspective
                                ? 'bg-blue-600/10 border-blue-500/40 shadow-sm ring-1 ring-blue-500/30'
                                : 'bg-[#0c0f17] border-white/[0.06] hover:border-white/[0.14]'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                                {m.model_name || mId}
                                {isCurrentPerspective && (
                                  <span className="text-[9px] px-1 py-0.2 rounded bg-blue-500/20 text-blue-300 font-mono">
                                    ACTIVE
                                  </span>
                                )}
                              </span>
                              <ActionBadge action={m.action} size="sm" />
                            </div>
                            <div className="text-[11px] font-mono text-slate-400">
                              Severity: <strong className="text-white">{m.severity?.score.toFixed(1)}</strong> ({m.severity?.band})
                            </div>
                            <div className="space-y-1">
                              {Object.entries(m.probabilities || {}).map(([lbl, p]) => (
                                <div key={lbl} className="flex justify-between text-[10px] font-mono text-slate-400">
                                  <span>{lbl}:</span>
                                  <span className={m.per_label_flags?.[lbl] ? 'text-rose-400 font-bold' : ''}>
                                    {(p * 100).toFixed(1)}%
                                  </span>
                                </div>
                              ))}
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Reasoning list */}
                    {activeVerdict.reasoning && activeVerdict.reasoning.length > 0 && (
                      <div className="pt-2 border-t border-white/[0.06] text-xs text-slate-400">
                        <span className="font-medium text-slate-300">
                          Policy Reasoning ({activeVerdict.model_name || selectedViewModel}):
                        </span>
                        <ul className="list-disc pl-4 mt-1 space-y-0.5 text-[11px] text-slate-400">
                          {activeVerdict.reasoning.map((r: string, i: number) => (
                            <li key={i}>{r}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Pagination Bar */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between pt-4 border-t border-white/[0.08] text-xs">
          <span className="text-slate-400 font-mono text-[11px]">
            Page {currentPage} of {totalPages}
          </span>
          <div className="flex items-center gap-2">
            <button
              onClick={() => onPageChange(currentPage - 1)}
              disabled={currentPage <= 1}
              className="px-3 py-1.5 rounded-md border border-white/[0.08] bg-white/[0.04] text-slate-300 hover:bg-white/[0.08] hover:text-white disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer font-medium"
            >
              Previous
            </button>
            <button
              onClick={() => onPageChange(currentPage + 1)}
              disabled={currentPage >= totalPages}
              className="px-3 py-1.5 rounded-md border border-white/[0.08] bg-white/[0.04] text-slate-300 hover:bg-white/[0.08] hover:text-white disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer font-medium"
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
