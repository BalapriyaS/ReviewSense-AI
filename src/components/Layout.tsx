import { useState, type ReactNode } from 'react';
import {
  BarChart3,
  Binary,
  BrainCircuit,
  Database,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import type { NavPage } from '../types/ml';

interface NavItem {
  id: NavPage;
  label: string;
  icon: typeof LayoutDashboard;
  complete?: boolean;
}

interface LayoutProps {
  activePage: NavPage;
  onNavigate: (page: NavPage) => void;
  stepStatus: {
    dataset: boolean;
    preprocessing: boolean;
    tfidf: boolean;
    training: boolean;
    evaluation: boolean;
  };
  children: ReactNode;
}

const PAGE_TITLES: Record<NavPage, string> = {
  overview: 'Overview',
  dataset: 'Dataset Explorer',
  preprocessing: 'Text Preprocessing',
  tfidf: 'Feature Extraction',
  training: 'Model Training',
  prediction: 'Sentiment Prediction',
  evaluation: 'Model Evaluation',
};

function BrandLogo() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#3659C9] text-white">
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M4 6h16M4 12h10M4 18h7" />
          <path d="m16 14 2 2 4-4" />
        </svg>
      </div>
      <span className="text-[15px] font-semibold tracking-tight text-[#172033] whitespace-nowrap">
        ReviewSense AI
      </span>
    </div>
  );
}

export function Layout({ activePage, onNavigate, stepStatus, children }: LayoutProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const navItems: NavItem[] = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'dataset', label: 'Dataset Explorer', icon: Database, complete: stepStatus.dataset },
    { id: 'preprocessing', label: 'Text Preprocessing', icon: SlidersHorizontal, complete: stepStatus.preprocessing },
    { id: 'tfidf', label: 'Feature Extraction', icon: Binary, complete: stepStatus.tfidf },
    { id: 'training', label: 'Model Training', icon: BrainCircuit, complete: stepStatus.training },
    { id: 'prediction', label: 'Sentiment Prediction', icon: MessageSquareText },
    { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3, complete: stepStatus.evaluation },
  ];

  const handleSelect = (page: NavPage) => {
    onNavigate(page);
    setMobileOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#172033] flex">
      {/* Desktop persistent left sidebar */}
      <aside className="hidden lg:flex lg:w-60 lg:flex-col lg:fixed lg:inset-y-0 bg-white border-r border-[#E5EAF1]">
        <div className="flex h-14 items-center px-5 border-b border-[#E5EAF1]">
          <BrandLogo />
        </div>

        <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto" aria-label="Workspace navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`w-full flex items-center justify-between gap-2.5 rounded-md px-3 py-2 text-[13.5px] font-medium transition-colors whitespace-nowrap cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3659C9] ${
                  isActive
                    ? 'bg-[#EEF2FF] text-[#3659C9]'
                    : 'text-[#475569] hover:bg-[#F8FAFC] hover:text-[#172033]'
                }`}
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Icon className={`h-4 w-4 shrink-0 ${isActive ? 'text-[#3659C9]' : 'text-[#64748B]'}`} />
                  <span className="truncate">{item.label}</span>
                </span>
                {item.complete && (
                  <span className="text-[11px] font-mono text-[#16865B] shrink-0">Done</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="px-5 py-4 border-t border-[#E5EAF1]">
          <p className="text-xs font-medium text-[#172033]">Amazon Review Sentiment</p>
          <p className="mt-0.5 text-[11.5px] text-[#64748B] leading-snug">
            TF-IDF · Logistic Regression · Naive Bayes
          </p>
        </div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <button
            type="button"
            className="fixed inset-0 bg-[#172033]/30"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
          />
          <aside className="relative z-50 flex w-64 max-w-[80vw] flex-col bg-white border-r border-[#E5EAF1]">
            <div className="flex h-14 items-center justify-between px-4 border-b border-[#E5EAF1]">
              <BrandLogo />
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="p-1.5 text-[#64748B] hover:text-[#172033] rounded-md"
                aria-label="Close menu"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto" aria-label="Mobile navigation">
              {navItems.map((item) => {
                const Icon = item.icon;
                const isActive = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelect(item.id)}
                    aria-current={isActive ? 'page' : undefined}
                    className={`w-full flex items-center justify-between gap-2.5 rounded-md px-3 py-2.5 text-sm font-medium transition-colors whitespace-nowrap cursor-pointer ${
                      isActive
                        ? 'bg-[#EEF2FF] text-[#3659C9]'
                        : 'text-[#475569] hover:bg-[#F8FAFC] hover:text-[#172033]'
                    }`}
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon className={`h-4 w-4 shrink-0 ${isActive ? 'text-[#3659C9]' : 'text-[#64748B]'}`} />
                      <span>{item.label}</span>
                    </span>
                    {item.complete && <span className="text-[11px] font-mono text-[#16865B]">Done</span>}
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main area */}
      <div className="flex-1 lg:pl-60 min-w-0 flex flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-4 bg-white border-b border-[#E5EAF1] px-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden inline-flex items-center justify-center rounded-md p-2 text-[#475569] hover:bg-[#F8FAFC] hover:text-[#172033]"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <h1 className="text-[15px] font-semibold text-[#172033] truncate">
              {PAGE_TITLES[activePage]}
            </h1>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <div className="flex h-7 w-7 items-center justify-center rounded-full bg-[#EEF2FF] text-[11px] font-semibold text-[#3659C9]">
              RS
            </div>
            <span className="hidden sm:inline text-xs font-medium text-[#475569] whitespace-nowrap">
              ML Workbench
            </span>
          </div>
        </header>

        <main className="flex-1 w-full max-w-[1200px] mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
          {children}
        </main>
      </div>
    </div>
  );
}
