"use client";

import { useState } from "react";
import { RotateCcw, ScanText, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { HarnessWindow } from "@/components/harness/harness-window";
import { useWizard } from "./wizard-provider";

export function WizardTopbar() {
  const { clearAllValues, restart } = useWizard();
  const [harnessOpen, setHarnessOpen] = useState(false);

  return (
    <div className="sticky top-0 z-10 flex h-14 items-center justify-end border-b bg-white px-6">
      <div className="flex gap-2">
        <Button
          variant="ghost"
          size="sm"
          onClick={clearAllValues}
          className="text-muted-foreground"
        >
          <Trash2 className="mr-1.5 h-4 w-4" />
          Clear Values
        </Button>
        <Button
          variant="outline"
          size="sm"
          onClick={restart}
        >
          <RotateCcw className="mr-1.5 h-4 w-4" />
          Restart
        </Button>
        <Button
          variant="default"
          size="sm"
          onClick={() => setHarnessOpen(true)}
        >
          <ScanText className="mr-1.5 h-4 w-4" />
          Harness
        </Button>
      </div>

      {harnessOpen && <HarnessWindow onClose={() => setHarnessOpen(false)} />}
    </div>
  );
}
