import { useRC } from "../store/context";
import { viewStep } from "../store/reducer";
import type { Layout } from "./RoomCal";
import { SpotsView } from "./SpotsView";
import { SetupView } from "./SetupView";
import { PhaseView } from "./PhaseView";
import { DesignView } from "./DesignView";
import { LoadView } from "./LoadView";
import { VerifyView } from "./VerifyView";

export function StepPane({ layout }: { layout: Layout }) {
  const { state } = useRC();
  switch (viewStep(state)) {
    case "setup":
      return <SetupView />;
    case "phase":
      return <PhaseView />;
    case "seat":
    case "spread":
      return <SpotsView layout={layout} />;
    case "design":
      return <DesignView />;
    case "load":
      return <LoadView />;
    case "verify":
      return <VerifyView />;
  }
}
