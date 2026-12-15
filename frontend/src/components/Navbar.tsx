import React from 'react';
import { Shield, Cpu, Database, BookOpen, Layers } from 'lucide-react';
import type { HealthResponse } from '../types/api';

interface NavbarProps {
  activeTab: 'moderate' | 'research';
  onSelectTab: (tab: 'moderate' | 'research') => void;
  health: HealthResponse | null;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onSelectTab,
  health,
}) => {
  return (
    <header className="sticky top-0 z-50 bg-[#07090e]/85 backdrop-blur-md border-b border-white/[0.07]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#111622] border border-white/[0.12] flex items-center justify-center text-blue-400 shadow-sm">
            <Shield size={18} className="stroke-[2.2]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold tracking-tight text-white text-base">
                Welcome to Civilization
              </span>
              <span className="text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/20 font-medium">
                v2.0
              </span>
            </div>
            <p className="text-[11px] text-slate-400 hidden sm:block tracking-normal">
              Multi-Label Toxicity Classification & Policy Engine
            </p>
          </div>
        </div>

        {/* Tab Navigation - Segmented Control */}
        <nav className="flex items-center p-1 bg-[#0d1017] rounded-lg border border-white/[0.08]">
          <button
            onClick={() => onSelectTab('moderate')}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-medium transition-all ${
              activeTab === 'moderate'
                ? 'bg-white/[0.10] text-white border border-white/[0.15] shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
            }`}
          >
            <Layers size={14} />
            <span>Moderate</span>
          </button>
          <button
            onClick={() => onSelectTab('research')}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-medium transition-all ${
              activeTab === 'research'
                ? 'bg-white/[0.10] text-white border border-white/[0.15] shadow-sm'
                : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
            }`}
          >
            <BookOpen size={14} />
            <span>Research</span>
          </button>
        </nav>

        {/* System Status Indicators */}
        <div className="hidden lg:flex items-center gap-2.5 text-xs">
          {/* Models */}
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0e121a] border border-white/[0.07] text-slate-300">
            <span className="w-1.5 h-1.5 rounded-full bg-blue-400" />
            <span className="text-[11px]">
              Serving: <strong className="text-white font-medium">Model 3 (DistilRoBERTa)</strong>
            </span>
          </div>

          {/* Hardware */}
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0e121a] border border-white/[0.07] text-slate-300">
            <Cpu size={12} className={health?.gpu_available ? 'text-emerald-400' : 'text-slate-400'} />
            <span className="text-[11px] font-mono">{health?.gpu_available ? 'RTX 3060 (CUDA)' : 'CPU Mode'}</span>
          </div>

          {/* Database */}
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0e121a] border border-white/[0.07] text-slate-300">
            <Database size={12} className={health?.mongodb_connected ? 'text-emerald-400' : 'text-amber-400'} />
            <span className="text-[11px]">{health?.mongodb_connected ? 'Atlas Online' : 'In-Memory'}</span>
          </div>
        </div>
      </div>
    </header>
  );
};
