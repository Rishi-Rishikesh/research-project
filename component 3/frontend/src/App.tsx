import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { AnalysisProvider } from "./context/AnalysisContext";
import { AnalysisResultsPage } from "./pages/AnalysisResultsPage";
import { ChatPage } from "./pages/ChatPage";
import { DatasetLibraryPage } from "./pages/DatasetLibraryPage";
import { DashboardPage } from "./pages/DashboardPage";
import { EvidenceExplorerPage } from "./pages/EvidenceExplorerPage";
import { FeedbackPage } from "./pages/FeedbackPage";
import { NewsAnalysisPage } from "./pages/NewsAnalysisPage";
import { NewsFeedPage } from "./pages/NewsFeedPage";

export function App() {
  return (
    <AnalysisProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<Navigate to="/datasets" replace />} />
            <Route path="datasets" element={<DatasetLibraryPage />} />
            <Route path="news" element={<NewsFeedPage />} />
            {/* Keep existing research screens available to existing deep links. */}
            <Route path="overview" element={<DashboardPage />} />
            <Route path="analysis" element={<NewsAnalysisPage />} />
            <Route path="results" element={<AnalysisResultsPage />} />
            <Route path="evidence" element={<EvidenceExplorerPage />} />
            <Route path="chat" element={<ChatPage />} />
            <Route path="feedback" element={<FeedbackPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AnalysisProvider>
  );
}
