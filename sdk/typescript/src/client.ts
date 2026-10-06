import type {
  ClientOptions,
  ImageInput,
  ModelCard,
  ModelsResponse,
  State,
  SystemOneRequest,
  SystemOneResult,
} from "./types.js";
import { KaneHttpError } from "./types.js";

/**
 * Typed client for a Kane decision server.
 *
 * Talks to POST /v1/systemone and GET /v1/models using the TypeSafe-compatible
 * wire shape. Model ids are kane-* rather than third-party brands. No API key
 * is required; Authorization is sent only when ``apiKey`` is provided.
 */
export class Client {
  private readonly endpoint: string;
  private readonly token: string | undefined;
  private readonly doFetch: typeof fetch;
  private readonly baseHeaders: Record<string, string>;

  constructor(options: ClientOptions) {
    this.endpoint = options.baseUrl.replace(/\/+$/, "");
    this.token = options.apiKey;
    this.doFetch = options.fetch ?? fetch;
    this.baseHeaders = { ...(options.defaultHeaders ?? {}) };
  }

  async systemone(request: SystemOneRequest): Promise<SystemOneResult> {
    const payload = {
      ...request,
      state: foldImagesIntoState(request.state, request.images),
    };
    // The wire format carries images inside state; the top-level convenience
    // field is not transmitted.
    const { images: _images, ...wirePayload } = payload;
    void _images;
    return this.sendJson<SystemOneResult>("POST", "/v1/systemone", {
      state: wirePayload.state,
      questions: wirePayload.questions,
      ...(wirePayload.model !== undefined ? { model: wirePayload.model } : {}),
    });
  }

  async models(): Promise<ModelCard[]> {
    const raw = await this.sendJson<ModelsResponse | ModelCard[]>(
      "GET",
      "/v1/models",
    );
    if (Array.isArray(raw)) {
      return raw;
    }
    if (
      raw !== null &&
      typeof raw === "object" &&
      Array.isArray((raw as ModelsResponse).models)
    ) {
      return [...(raw as ModelsResponse).models];
    }
    throw new TypeError("GET /v1/models expected { models: ModelCard[] }");
  }

  private async sendJson<T>(
    method: "GET" | "POST",
    path: string,
    body?: unknown,
  ): Promise<T> {
    const requestHeaders: Record<string, string> = {
      Accept: "application/json",
      ...this.baseHeaders,
    };
    if (this.token !== undefined && this.token.length > 0) {
      requestHeaders.Authorization = `Bearer ${this.token}`;
    }
    const requestInit: RequestInit = { method, headers: requestHeaders };
    if (body !== undefined) {
      requestHeaders["Content-Type"] = "application/json";
      requestInit.body = JSON.stringify(body, encodeWireValue);
    }
    const reply = await this.doFetch(`${this.endpoint}${path}`, requestInit);
    const responseText = await reply.text();
    let parsedBody: unknown = null;
    if (responseText.length > 0) {
      try {
        parsedBody = JSON.parse(responseText) as unknown;
      } catch {
        parsedBody = responseText;
      }
    }
    if (!reply.ok) {
      throw new KaneHttpError(
        `HTTP ${reply.status} ${method} ${path}`,
        reply.status,
        parsedBody,
      );
    }
    return parsedBody as T;
  }
}

/** Fold the optional top-level image list into state.images for the wire. */
export function foldImagesIntoState(
  state: State,
  images?: readonly ImageInput[],
): State {
  if (images === undefined) {
    return state;
  }
  if (state !== null && typeof state === "object" && !Array.isArray(state)) {
    return { ...(state as Record<string, unknown>), images };
  }
  return { text: state as string | number | boolean | null, images };
}

function encodeWireValue(_key: string, value: unknown): unknown {
  if (value instanceof Uint8Array) {
    // Base64 keeps image bytes JSON-safe; the server only checks for presence.
    let binary = "";
    const chunk = 0x8000;
    for (let offset = 0; offset < value.length; offset += chunk) {
      binary += String.fromCharCode(...value.subarray(offset, offset + chunk));
    }
    return btoa(binary);
  }
  return value;
}