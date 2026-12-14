import { useQuery } from "@tanstack/react-query";
import { get } from "../api/client.js";
import { modelNotice } from "../utils/clinical.js";
import Icon from "./Icon.jsx";

/** Invariant 8: every portal shows which kind of model is active: a mock, or a research model that is not validated
 *  for clinical use. Fail-safe: if health cannot be read, the mock notice is shown. */
export default function MockBanner() {
  const { data, isError } = useQuery({ queryKey: ["health"], queryFn: () => get("/health"), staleTime: 60_000 });
  return (
    <div className="mock-banner" role="note" id="mock-model-banner">
      <Icon name="alert" size={14} />
      {modelNotice(isError ? null : data && { ...data.model, mock_reason: data.ml_model?.mock_reason })}
    </div>
  );
}
