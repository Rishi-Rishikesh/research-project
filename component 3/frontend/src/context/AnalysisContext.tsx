import { createContext, useContext, useMemo, useState, type ReactNode } from "react";
import type { AnalysisResponse, DatasetPost } from "../api/types";

interface AnalysisContextValue {
  latestAnalysis: AnalysisResponse | null;
  setLatestAnalysis: (analysis: AnalysisResponse) => void;
  clearLatestAnalysis: () => void;
  selectedPost: DatasetPost | null;
  setSelectedPost: (post: DatasetPost | null) => void;
}

const AnalysisContext = createContext<AnalysisContextValue | null>(null);

export function AnalysisProvider({ children, initialAnalysis = null }: { children: ReactNode; initialAnalysis?: AnalysisResponse | null }) {
  const [latestAnalysis, setAnalysis] = useState<AnalysisResponse | null>(initialAnalysis);
  const [selectedPost, setSelectedPost] = useState<DatasetPost | null>(null);
  const value = useMemo<AnalysisContextValue>(() => ({
    latestAnalysis,
    setLatestAnalysis: setAnalysis,
    clearLatestAnalysis: () => setAnalysis(null),
    selectedPost,
    setSelectedPost,
  }), [latestAnalysis, selectedPost]);
  return <AnalysisContext.Provider value={value}>{children}</AnalysisContext.Provider>;
}

export function useAnalysis() {
  const value = useContext(AnalysisContext);
  if (!value) throw new Error("useAnalysis must be used inside AnalysisProvider");
  return value;
}
