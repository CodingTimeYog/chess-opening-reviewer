import { useEffect, useState } from "react";
import { api, DEFAULT_API_URL, getApiUrl, setApiUrl } from "../api/client";

type Status = "checking" | "ok" | "down";

/** Shows whether the backend answers, and lets the URL be changed. */
export default function ServerStatus({ onChange }: { onChange?: (ok: boolean) => void }) {
  const [status, setStatus] = useState<Status>("checking");
  const [url, setUrl] = useState(getApiUrl());
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(url);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setStatus("checking");
    api
      .health()
      .then(() => !cancelled && (setStatus("ok"), onChange?.(true)))
      .catch(() => !cancelled && (setStatus("down"), onChange?.(false)));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url, attempt]);

  const save = () => {
    setApiUrl(draft);
    setUrl(getApiUrl());
    setEditing(false);
  };

  return (
    <div className={`server server--${status}`} role="status">
      <span className="server__dot" aria-hidden="true" />
      <div className="server__body">
        {status === "checking" && <p>Connecting to {url}…</p>}
        {status === "ok" && <p>Backend connected at {url}</p>}
        {status === "down" && (
          <>
            <p>
              <strong>No backend at {url}.</strong> Start it from <code>backend/</code>:
            </p>
            <pre>uv run uvicorn chess_trainer.api.app:create_app --factory --port 8000</pre>
            <p className="muted">It takes about 11 seconds to load. Then retry.</p>
          </>
        )}
        {editing ? (
          <form
            className="server__edit"
            onSubmit={(e) => {
              e.preventDefault();
              save();
            }}
          >
            <label htmlFor="api-url">Backend URL</label>
            <input id="api-url" value={draft} onChange={(e) => setDraft(e.target.value)} />
            <button type="submit" className="btn btn--small">Save</button>
            <button
              type="button"
              className="btn btn--small btn--quiet"
              onClick={() => setDraft(DEFAULT_API_URL)}
            >
              Use default
            </button>
          </form>
        ) : (
          <div className="server__actions">
            {status === "down" && (
              <button className="btn btn--small" onClick={() => setAttempt((n) => n + 1)}>
                Retry
              </button>
            )}
            <button className="link" onClick={() => (setDraft(url), setEditing(true))}>
              Change backend URL
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
