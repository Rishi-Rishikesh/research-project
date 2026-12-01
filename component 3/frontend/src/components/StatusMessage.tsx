import { AlertCircle, CheckCircle2, Info, LoaderCircle } from "lucide-react";

export function LoadingState({ label = "Loading" }: { label?: string }) {
  return <div className="state-box state-loading" role="status"><LoaderCircle className="spin" size={19} /> <span>{label}</span></div>;
}

export function ErrorState({ message, retry }: { message: string; retry?: () => void }) {
  return (
    <div className="state-box state-error" role="alert">
      <AlertCircle size={19} />
      <div className="state-message"><strong>Something needs attention</strong><span>{message}</span></div>
      {retry && <button className="button button-small button-outline" onClick={retry}>Try again</button>}
    </div>
  );
}

export function InfoState({ title, children }: { title: string; children: string }) {
  return <div className="state-box state-info"><Info size={19} /><div className="state-message"><strong>{title}</strong><span>{children}</span></div></div>;
}

export function SuccessNotice({ children }: { children: string }) {
  return <div className="success-notice" role="status"><CheckCircle2 size={18} />{children}</div>;
}
