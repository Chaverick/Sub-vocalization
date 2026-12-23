export interface Env {
  DB: D1Database;
  ALLOWED_ORIGINS?: string;
  GEMINI_API_KEY?: string;
  GEMINI_MODEL?: string;
  LIP_TARGET_FPS?: string;
  APP_PASSCODE?: string;
  SESSION_IDLE_MINUTES?: string;
  MIN_VAL_SAMPLES?: string;
  GITHUB_DISPATCH_REPO?: string;
  GITHUB_DISPATCH_TOKEN?: string;
  REPORT_TIMEZONE?: string;
}

export const CALIBRATION_DRILLS = [
  { id: "v01", category: "visemes", text: "Please pack my box with five dozen liquor jugs." },
  { id: "v02", category: "visemes", text: "She sells seashells smoothly by the seashore." },
  { id: "v03", category: "visemes", text: "Think through both paths before pushing the fix." },
  { id: "v04", category: "coding", text: "Check the git diff and run the unit tests now." },
  { id: "v05", category: "desk", text: "Open a new tab and summarize this document." },
  { id: "v06", category: "visemes", text: "Move the blue button above the search bar." },
  { id: "v07", category: "coding", text: "Wait five minutes while I review the pull request." },
  { id: "v08", category: "velars", text: "Can you explain why this function throws an error?" },
  { id: "v09", category: "desk", text: "Let's schedule a quick follow-up for Thursday afternoon." },
  { id: "v10", category: "digits", text: "Zero, one, two, three, four, five, six, seven, eight, nine." },
  { id: "v11", category: "commands", text: "Yes, no, stop, undo, paste, send, cancel, retry." },
  { id: "v12", category: "desk", text: "Write a concise reply saying I will take a look today." },
] as const;

export const MILESTONE_THRESHOLDS = [90, 95, 98, 99] as const;
export const CLEAN_MIN_VISIBILITY = 0.85;
export const CLEAN_MIN_BRIGHTNESS = 55.0;
