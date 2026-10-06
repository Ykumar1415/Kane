/** Request and response types shared by the Kane HTTP surface. */

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonObject | JsonValue[];
export type JsonObject = { readonly [key: string]: JsonValue };

/** Image payload: a data URL / base64 string, or raw bytes. */
export type ImageInput = string | Uint8Array;

/**
 * State can be a string, any JSON value, or an object carrying ``images``.
 * Use ``StateWithImages`` semantics by passing ``images`` through
 * ``SystemOneRequest.images`` when that is more convenient.
 */
export type StateObject = {
  readonly [key: string]: JsonValue | readonly ImageInput[] | undefined;
  readonly images?: readonly ImageInput[];
};

export type State = string | JsonValue | StateObject;

export type NoulQuestion = {
  readonly type: "noul";
  readonly instructions?: JsonValue;
  readonly criteria?: {
    readonly true?: string | null;
    readonly false?: string | null;
  };
};

export type ChoiceQuestion = {
  readonly type: "choice";
  readonly instructions?: JsonValue;
  readonly criteria: { readonly [option: string]: string | null };
};

export type ScoreQuestion = {
  readonly type: "score";
  readonly instructions?: JsonValue;
  /** Rubric levels ordered from lowest to highest (2..10). */
  readonly criteria: readonly (string | null)[];
};

export type Question = NoulQuestion | ChoiceQuestion | ScoreQuestion;
export type Questions = { readonly [id: string]: Question };

export type NoulAnswer = {
  readonly type: "noul";
  readonly noul: number;
};

export type ChoiceAnswer = {
  readonly type: "choice";
  readonly choice: string;
  readonly probabilities: { readonly [option: string]: number };
  readonly confidence: number;
};

export type ScoreAnswer = {
  readonly type: "score";
  readonly score: number;
  /** Rubric levels ordered from lowest to highest (see architecture.md). */
  readonly legend: readonly (string | null)[];
  readonly probabilities: { readonly [level: string]: number };
  readonly confidence: number;
};

export type Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer;

export type RoutingReason = "explicit" | "images" | "text";

export type Routing = {
  readonly checkpoint: string;
  readonly reason: RoutingReason;
  readonly design_id?: string;
  readonly alias?: string;
  readonly alias_unresolved?: boolean;
  readonly requested?: string;
  readonly note?: string;
};

export type Usage = {
  readonly input_tokens: number;
  readonly output_tokens: number;
};

export type SystemOneRequest = {
  readonly state: State;
  readonly questions: Questions;
  readonly model?: string;
  /**
   * Convenience image list merged into ``state.images`` for the wire.
   * When ``state`` already has ``images``, this field wins if provided.
   */
  readonly images?: readonly ImageInput[];
};

export type SystemOneResult = {
  readonly model: string;
  readonly answers: { readonly [id: string]: Answer };
  readonly routing?: Routing;
  readonly usage: Usage;
};

export type ModelCard = {
  readonly name: string;
  readonly description: string;
  readonly release_date: string;
  readonly aliases?: readonly string[];
  readonly status?: string;
};

/** Body returned by GET /v1/models. */
export type ModelsResponse = {
  readonly models: readonly ModelCard[];
};

export type ClientOptions = {
  readonly baseUrl: string;
  /** Optional Bearer token. When omitted, no Authorization header is sent. */
  readonly apiKey?: string;
  readonly fetch?: typeof fetch;
  readonly defaultHeaders?: Record<string, string>;
};

export class KaneHttpError extends Error {
  readonly status: number;
  readonly body: unknown;

  constructor(message: string, status: number, body: unknown) {
    super(message);
    this.name = "KaneHttpError";
    this.status = status;
    this.body = body;
  }
}