import { useQuery } from "@tanstack/react-query";
import { get } from "../api/client.js";
import { MODEL_STATUS, modelNotice } from "../utils/clinical.js";

/** Invariant 8: every portal says which kind of model is active. While the status loads it says so; if the status
 *  cannot be read it says the status is unknown. Every state carries "NOT FOR CLINICAL USE". */
export default function ModelStatusBanner() {
  const { data, isPending, isError } = useQuery({ queryKey: ["health"], queryFn: () => get("/health"), staleTime: 60_000 });
  const checking = isPending && !isError;
  const text = checking ? MODEL_STATUS.checking
    : modelNotice(isError ? null : { ...data.model, mock_reason: data.ml_model?.mock_reason });
  return (
    <div className={`model-banner${checking ? " model-banner--checking" : ""}`} role="status" aria-live="polite" id="model-status-banner">
      {text}
    </div>
  );
}
