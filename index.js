/**
 * index.js
 * OpenAI GA Realtime Speech-to-Speech WebSocket server for AVR STS.
 *
 * Drop-in migration from beta realtime to GA Realtime.
 *
 * Client Protocol:
 * - Send {"type": "init", "uuid": "uuid"} to initialize session
 * - Send {"type": "audio", "audio": "base64_encoded_audio"} to stream audio
 * - Receive {"type": "audio", "audio": "base64_encoded_audio"} for responses
 * - Receive {"type": "error", "message": "error_message"} for fatal errors
 * - Receive {"type": "transcript", "role": "user|agent", "text": "..."} for transcripts
 * - Receive {"type": "interruption"} on barge-in
 *
 * AVR-side audio:
 * - PCM16 LE, mono, 8 kHz, base64
 *
 * OpenAI-side audio:
 * - PCM16, mono, 24 kHz, base64
 */

const WebSocket = require("ws");
const axios = require("axios");
const fs = require("fs").promises;
const { create } = require("@alexanderolsen/libsamplerate-js");
const { loadTools, getToolHandler } = require("./loadTools");

require("dotenv").config();

const OPENAI_RATE = 24000;
const AVR_RATE = 8000;
const AVR_FRAME_SAMPLES = 160;

const TERMINAL_TOOLS = new Set(
  String(process.env.TERMINAL_TOOL_NAMES || "avr_hangup,hangup,end_call")
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean)
);

function boolEnv(name, fallback = false) {
  if (process.env[name] === undefined) return fallback;
  return String(process.env[name]).toLowerCase() === "true";
}

function numEnv(name, fallback) {
  const value = Number(process.env[name]);
  return Number.isFinite(value) ? value : fallback;
}

function safeJsonParse(value, fallback = {}) {
  try {
    if (!value) return fallback;
    return JSON.parse(value);
  } catch {
    return fallback;
  }
}

function safeStringify(value) {
  if (typeof value === "string") return value;

  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function stringifyToolOutput(content) {
  const max = Number(process.env.MAX_TOOL_RESULT_CHARS || 24000);
  const text = safeStringify(content);

  if (text.length <= max) return text;

  return `${text.slice(0, max)}\n\n[TRUNCATED]`;
}

function sendJson(ws, payload) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return false;
  ws.send(JSON.stringify(payload));
  return true;
}

function connectToOpenAI() {
  const model = process.env.OPENAI_MODEL || "gpt-realtime-2";
  console.log("Connecting to OpenAI GA Realtime with model:", model);

  return new WebSocket(
    `wss://api.openai.com/v1/realtime?model=${encodeURIComponent(model)}`,
    {
      headers: {
        Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
      },
      perMessageDeflate: false,
    }
  );
}

function buildTurnDetection() {
  if (boolEnv("OPENAI_DISABLE_VAD", false)) {
    return null;
  }

  const vadType = process.env.OPENAI_VAD_TYPE || "semantic_vad";

  if (vadType === "server_vad") {
    return {
      type: "server_vad",
      create_response: true,
      interrupt_response: true,
      threshold: numEnv("OPENAI_VAD_THRESHOLD", 0.5),
      prefix_padding_ms: numEnv("OPENAI_VAD_PREFIX_PADDING_MS", 300),
      silence_duration_ms: numEnv("OPENAI_VAD_SILENCE_MS", 500),
    };
  }

  return {
    type: "semantic_vad",
    create_response: true,
    interrupt_response: true,
    eagerness: process.env.OPENAI_VAD_EAGERNESS || "medium",
  };
}

function isFatalOpenAIError(err) {
  const code = (err?.code || "").toLowerCase();
  const type = (err?.type || "").toLowerCase();
  const param = (err?.param || "").toLowerCase();
  const msg = (err?.message || "").toLowerCase();
  const text = `${code} ${type} ${param} ${msg}`;

  return (
    text.includes("invalid_api_key") ||
    text.includes("unauthorized") ||
    text.includes("forbidden") ||
    text.includes("insufficient_quota") ||
    text.includes("billing") ||
    text.includes("invalid_model") ||
    text.includes("model_not_found") ||
    text.includes("unknown_parameter") ||
    text.includes("missing_required") ||
    text.includes("missing required") ||
    text.includes("invalid_value") ||
    text.includes("invalid value") ||
    text.includes("unsupported") ||
    text.includes("session.update") ||
    text.includes("invalid_request_error")
  );
}

function isRecoverableOpenAIError(err) {
  const code = (err?.code || "").toLowerCase();
  const type = (err?.type || "").toLowerCase();
  const param = (err?.param || "").toLowerCase();
  const msg = (err?.message || "").toLowerCase();
  const text = `${code} ${type} ${param} ${msg}`;

  return (
    text.includes("conversation_already_has_active_response") ||
    text.includes("already has an active response") ||
    text.includes("response_cancel_not_active") ||
    text.includes("no active response") ||
    text.includes("input_audio_buffer_commit_empty") ||
    text.includes("buffer is empty") ||
    text.includes("buffer too small") ||
    text.includes("conversation item not found") ||
    text.includes("cannot truncate") ||
    text.includes("already cancelled") ||
    text.includes("already canceled")
  );
}

function normalizeToolForRealtime(tool) {
  if (!tool || typeof tool !== "object") return null;

  if (tool.type === "function" && tool.name) {
    return tool;
  }

  if (tool.name) {
    return {
      type: "function",
      name: tool.name,
      description: tool.description || tool.name,
      parameters: tool.parameters || tool.input_schema || {
        type: "object",
        properties: {},
      },
    };
  }

  if (tool.function?.name) {
    return {
      type: "function",
      name: tool.function.name,
      description: tool.function.description || tool.function.name,
      parameters: tool.function.parameters || tool.function.input_schema || {
        type: "object",
        properties: {},
      },
    };
  }

  return tool;
}

function loadRealtimeTools() {
  const rawTools = loadTools();

  if (!Array.isArray(rawTools)) return [];

  return rawTools
    .map(normalizeToolForRealtime)
    .filter(Boolean);
}

function handleClientConnection(clientWs) {
  console.log("New client WebSocket connection received");

  let sessionUuid = null;
  let ws = null;
  let cleanedUp = false;

  let downsampler = null;
  let upsampler = null;

  let audioBuffer8k = [];
  let pendingInputAudio8k = [];
  let openaiSessionReady = false;

  const HEARTBEAT_MS = Number(process.env.HEARTBEAT_MS || 15000);
  const heartbeat = setInterval(() => {
    try {
      if (ws && ws.readyState === WebSocket.OPEN) ws.ping();
      if (clientWs && clientWs.readyState === WebSocket.OPEN) clientWs.ping();
    } catch {
      // heartbeat must never crash the call
    }
  }, HEARTBEAT_MS);

  let firstAudioLogged = false;

  let appendedBytesSinceCommit = 0;
  let inSpeech = false;
  let committedThisTurn = false;

  let responseActive = false;
  let pendingResponseCreate = false;
  let responseStartedAtMs = 0;

  let suppressOutputAudio = false;
  const BARGE_IN_TAIL_MS = Number(process.env.OPENAI_BARGE_IN_TAIL_MS || 80);
  let suppressOutputAudioAtMs = 0;

  let currentAssistantItemId = null;
  let currentAssistantAudioPlayedMs = 0;

  const handledFunctionCalls = new Set();

  async function initializeResamplersForCall() {
    if (downsampler && upsampler) return;

    downsampler = await create(1, OPENAI_RATE, AVR_RATE);
    upsampler = await create(1, AVR_RATE, OPENAI_RATE);
    console.log("Per-call audio resamplers initialized");
  }

  function markResponseActive(reason) {
    if (!responseActive) {
      responseActive = true;
      responseStartedAtMs = Date.now();

      if (boolEnv("DEBUG_OPENAI_EVENTS", false)) {
        console.log(`Response active (${reason})`);
      }
    }
  }

  function markResponseDone(reason) {
    responseActive = false;
    suppressOutputAudio = false;
    suppressOutputAudioAtMs = 0;
    currentAssistantItemId = null;
    currentAssistantAudioPlayedMs = 0;

    if (pendingResponseCreate) {
      pendingResponseCreate = false;
      requestResponseCreate(`drain_pending_after_${reason}`);
    }
  }

  function trackAssistantItem(message) {
    const item = message?.item || message?.output_item;
    if (!item) return;

    if (
      item.id &&
      (item.role === "assistant" ||
        item.type === "message" ||
        item.type === "assistant_message")
    ) {
      currentAssistantItemId = item.id;
      currentAssistantAudioPlayedMs = 0;
    }
  }

  function flushPendingAudioToOpenAI() {
    if (!openaiSessionReady || !ws || ws.readyState !== WebSocket.OPEN) return;

    while (pendingInputAudio8k.length) {
      const chunk8k = pendingInputAudio8k.shift();

      if (!chunk8k || chunk8k.length < 2 || chunk8k.length % 2 !== 0) {
        continue;
      }

      const upsampledAudio = convert8kTo24k(chunk8k);
      if (!upsampledAudio.length) continue;

      appendedBytesSinceCommit += upsampledAudio.length;

      sendJson(ws, {
        type: "input_audio_buffer.append",
        audio: upsampledAudio.toString("base64"),
      });
    }
  }

  function requestResponseCreate(reason, payload = null) {
    try {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;

      if (responseActive) {
        pendingResponseCreate = true;
        console.log(`Queueing response.create (${reason}): response already active`);
        return;
      }

      console.log(`-> OpenAI response.create (${reason})`);

      sendJson(ws, payload || { type: "response.create" });

      // Optimistic state prevents duplicate response.create races.
      markResponseActive(`sent:${reason}`);
    } catch (error) {
      console.error(`Failed to request response.create (${reason}):`, error);
    }
  }

  function processOpenAIAudioChunk(inputBuffer) {
    const safeLength = inputBuffer.length - (inputBuffer.length % 2);

    if (safeLength < 2 || !downsampler) return [];

    const inputSamples = new Int16Array(
      inputBuffer.buffer,
      inputBuffer.byteOffset,
      Math.floor(safeLength / 2)
    );

    const downsampledSamples = downsampler.full(inputSamples);
    audioBuffer8k = audioBuffer8k.concat(Array.from(downsampledSamples));

    const audioFrames = [];

    while (audioBuffer8k.length >= AVR_FRAME_SAMPLES) {
      const frame = audioBuffer8k.slice(0, AVR_FRAME_SAMPLES);
      audioBuffer8k = audioBuffer8k.slice(AVR_FRAME_SAMPLES);

      audioFrames.push(Buffer.from(Int16Array.from(frame).buffer));
    }

    return audioFrames;
  }

  function convert8kTo24k(inputBuffer) {
    const safeLength = inputBuffer.length - (inputBuffer.length % 2);

    if (safeLength < 2 || !upsampler) return Buffer.alloc(0);

    const inputSamples = new Int16Array(
      inputBuffer.buffer,
      inputBuffer.byteOffset,
      Math.floor(safeLength / 2)
    );

    const upsampledSamples = upsampler.full(inputSamples);
    return Buffer.from(Int16Array.from(upsampledSamples).buffer);
  }

  async function resolveInstructions() {
    if (process.env.OPENAI_INSTRUCTIONS) {
      console.log("Using OPENAI_INSTRUCTIONS from environment variable");
      return process.env.OPENAI_INSTRUCTIONS;
    }

    if (process.env.OPENAI_URL_INSTRUCTIONS) {
      console.log("Using OPENAI_URL_INSTRUCTIONS from environment variable");

      try {
        const response = await axios.get(process.env.OPENAI_URL_INSTRUCTIONS, {
          headers: {
            "Content-Type": "application/json",
            "X-AVR-UUID": sessionUuid,
          },
          timeout: Number(process.env.OPENAI_INSTRUCTIONS_TIMEOUT_MS || 5000),
        });

        const data = response.data;

        if (typeof data === "string" && data.trim()) {
          return data;
        }

        if (
          data &&
          typeof data === "object" &&
          typeof data.system === "string" &&
          data.system.trim()
        ) {
          return data.system;
        }

        console.warn("OPENAI_URL_INSTRUCTIONS returned unexpected or empty payload; using default instructions");
      } catch (error) {
        console.error(
          `Error loading instructions from ${process.env.OPENAI_URL_INSTRUCTIONS}: ${error.message}`
        );
      }
    }

    if (process.env.OPENAI_FILE_INSTRUCTIONS) {
      console.log("Using OPENAI_FILE_INSTRUCTIONS from environment variable");

      try {
        const data = await fs.readFile(process.env.OPENAI_FILE_INSTRUCTIONS, "utf8");

        if (data.trim()) return data;

        console.warn("OPENAI_FILE_INSTRUCTIONS is empty; using default instructions");
      } catch (error) {
        console.error(
          `Error loading instructions from ${process.env.OPENAI_FILE_INSTRUCTIONS}: ${error.message}`
        );
      }
    }

    console.log("Using default instructions");
    return "You are a helpful assistant that can answer questions and help with tasks.";
  }

  async function buildSessionUpdate() {
    const session = {
      type: "realtime",
      model: process.env.OPENAI_MODEL || "gpt-realtime-2",
      output_modalities: ["audio"],

      audio: {
        input: {
          format: { type: "audio/pcm", rate: OPENAI_RATE },
          turn_detection: buildTurnDetection(),
        },
        output: {
          format: { type: "audio/pcm", rate: OPENAI_RATE },
          voice: process.env.OPENAI_VOICE || "marin",
        },
      },

      instructions: await resolveInstructions(),
      tool_choice: "auto",
    };

    if (process.env.OPENAI_VOICE_SPEED !== undefined) {
      const speed = Number(process.env.OPENAI_VOICE_SPEED);

      if (Number.isFinite(speed)) {
        session.audio.output.speed = speed;
      }
    }

    if (boolEnv("OPENAI_TRANSCRIBE_USER", true)) {
      session.audio.input.transcription = {
        model: process.env.OPENAI_TRANSCRIPTION_MODEL || "gpt-4o-transcribe",
        language:
          process.env.OPENAI_TRANSCRIPTION_LANGUAGE ||
          process.env.OPENAI_LANGUAGE ||
          "ru",
      };
    }

    if (boolEnv("OPENAI_INPUT_NOISE_REDUCTION", true)) {
      session.audio.input.noise_reduction = {
        type: process.env.OPENAI_INPUT_NOISE_REDUCTION_TYPE || "near_field",
      };
    }

    try {
      session.tools = loadRealtimeTools();
      console.log(`Loaded ${session.tools.length} tools for OpenAI`);
    } catch (error) {
      console.error(`Error loading tools for OpenAI: ${error.message}`);
    }

    console.log("Sending session.update", {
      model: session.model,
      voice: session.audio?.output?.voice,
      turn_detection: session.audio?.input?.turn_detection,
      transcription: session.audio?.input?.transcription || null,
      noise_reduction: session.audio?.input?.noise_reduction || null,
      tools: Array.isArray(session.tools) ? session.tools.length : 0,
      instructionsLen:
        typeof session.instructions === "string"
          ? session.instructions.length
          : null,
    });

    return {
      type: "session.update",
      session,
    };
  }

  function buildInitialResponsePayload() {
    const allowedModes = new Set([
      "explicit_greeting",
      "system_prompt",
      "wait_for_user",
    ]);
    const configuredMode = String(
      process.env.OPENAI_INITIAL_RESPONSE_MODE || "system_prompt"
    ).trim();
    let mode = allowedModes.has(configuredMode)
      ? configuredMode
      : "system_prompt";
    const greetingText =
      typeof process.env.OPENAI_GREETING === "string"
        ? process.env.OPENAI_GREETING.trim()
        : "";

    if (configuredMode && !allowedModes.has(configuredMode)) {
      console.warn(
        "Unknown OPENAI_INITIAL_RESPONSE_MODE=" + configuredMode + "; using system_prompt"
      );
    }

    if (mode === "explicit_greeting" && !greetingText) {
      console.warn(
        "OPENAI_INITIAL_RESPONSE_MODE=explicit_greeting requires OPENAI_GREETING; using system_prompt"
      );
      mode = "system_prompt";
    }

    if (mode === "wait_for_user") {
      return {
        reason: "wait_for_user",
        payload: null,
      };
    }

    const response = {
      output_modalities: ["audio"],
    };

    if (mode === "explicit_greeting") {
      response.instructions =
        "Say exactly the following text and do not add anything else: " + greetingText;
    }

    // No tool_choice:"none" here:
    // startup tools such as get_required_startup_context must be callable before first speech.
    return {
      reason:
        mode === "explicit_greeting"
          ? "initial_explicit_greeting"
          : "initial_system_prompt",
      payload: {
        type: "response.create",
        response,
      },
    };
  }

  async function handleFunctionCall(message) {
    console.log("Function call arguments streaming completed", message);

    const dedupeKey =
      message.call_id ||
      `${message.response_id || "no_response"}:${message.item_id || "no_item"}:${message.name}`;

    if (handledFunctionCalls.has(dedupeKey)) {
      console.warn("Skipping duplicate function call:", dedupeKey);
      return;
    }

    handledFunctionCalls.add(dedupeKey);

    const handler = getToolHandler(message.name);

    if (!handler) {
      console.error(`No handler found for tool: ${message.name}`);

      if (message.call_id) {
        sendJson(ws, {
          type: "conversation.item.create",
          item: {
            type: "function_call_output",
            call_id: message.call_id,
            output: `No handler found for tool: ${message.name}`,
          },
        });

        requestResponseCreate("missing_tool_handler");
      }

      return;
    }

    const args = safeJsonParse(message.arguments, {});

    try {
      const content = await handler(sessionUuid, args);
      const output = stringifyToolOutput(content);

      console.log("Tool response:", output);

      if (message.call_id) {
        sendJson(ws, {
          type: "conversation.item.create",
          item: {
            type: "function_call_output",
            call_id: message.call_id,
            output,
          },
        });
      } else {
        sendJson(ws, {
          type: "conversation.item.create",
          item: {
            type: "message",
            role: "system",
            content: [
              {
                type: "input_text",
                text: `Tool output (no call_id provided by server):\n${output}`,
              },
            ],
          },
        });
      }

      if (TERMINAL_TOOLS.has(message.name)) {
        console.log(`Terminal tool executed: ${message.name}; closing call`);
        setTimeout(cleanup, Number(process.env.TERMINAL_TOOL_CLEANUP_DELAY_MS || 100));
        return;
      }

      if (!responseActive) {
        requestResponseCreate(`after_tool_${message.name}`);
      } else {
        pendingResponseCreate = true;
        console.log("Tool output sent while response active; queued response.create");
      }
    } catch (error) {
      console.error(`Error executing tool ${message.name}:`, error);

      if (TERMINAL_TOOLS.has(message.name)) {
        setTimeout(cleanup, Number(process.env.TERMINAL_TOOL_CLEANUP_DELAY_MS || 100));
        return;
      }

      if (message.call_id) {
        try {
          sendJson(ws, {
            type: "conversation.item.create",
            item: {
              type: "function_call_output",
              call_id: message.call_id,
              output: `ERROR: ${error?.message || String(error)}`,
            },
          });

          if (!responseActive) {
            requestResponseCreate(`after_tool_error_${message.name}`);
          } else {
            pendingResponseCreate = true;
          }
        } catch (_) {
          // best effort
        }
      }
    }
  }

  function handleOpenAIError(message) {
    const err = message.error || message;
    console.error("OpenAI API error:", err);

    if (err?.code === "response_cancel_not_active") {
      console.warn("Ignoring non-fatal cancel error:", err);
      responseActive = false;
      suppressOutputAudio = false;
      suppressOutputAudioAtMs = 0;
      return;
    }

    if (err?.code === "conversation_already_has_active_response") {
      markResponseActive("server_error_active_response");
      pendingResponseCreate = false;
      return;
    }

    if (isRecoverableOpenAIError(err)) {
      return;
    }

    if (!isFatalOpenAIError(err)) {
      return;
    }

    sendJson(clientWs, {
      type: "error",
      message: err?.message || "OpenAI API error",
    });

    cleanup();
  }

  function handleBargeIn() {
    console.log("Audio streaming started");

    appendedBytesSinceCommit = 0;
    inSpeech = true;
    committedThisTurn = false;

    suppressOutputAudio = true;
    suppressOutputAudioAtMs = Date.now() + BARGE_IN_TAIL_MS;

    if (responseActive) {
      sendJson(ws, { type: "response.cancel" });
      console.log("-> OpenAI response.cancel (barge-in)");
    }

    if (currentAssistantItemId && currentAssistantAudioPlayedMs > 0) {
      sendJson(ws, {
        type: "conversation.item.truncate",
        item_id: currentAssistantItemId,
        content_index: 0,
        audio_end_ms: currentAssistantAudioPlayedMs,
      });

      console.log("-> OpenAI conversation.item.truncate (barge-in)", {
        item_id: currentAssistantItemId,
        audio_end_ms: currentAssistantAudioPlayedMs,
      });
    }

    sendJson(clientWs, { type: "interruption" });
  }

  async function initializeOpenAIConnection() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      console.warn("OpenAI connection already initialized for this client");
      return;
    }

    try {
      await initializeResamplersForCall();
    } catch (error) {
      console.error("Failed to initialize per-call resamplers:", error);
      sendJson(clientWs, {
        type: "error",
        message: "Failed to initialize audio pipeline",
      });
      cleanup();
      return;
    }

    ws = connectToOpenAI();

    ws.on("open", async () => {
      console.log("WebSocket connected to OpenAI");

      try {
        const obj = await buildSessionUpdate();
        sendJson(ws, obj);
      } catch (error) {
        console.error("Failed to build/send session.update:", error);
        sendJson(clientWs, {
          type: "error",
          message: "Failed to configure OpenAI session",
        });
        cleanup();
      }
    });

    ws.on("message", async (data) => {
      try {
        const message = JSON.parse(data);

        switch (message.type) {
          case "error":
            handleOpenAIError(message);
            break;

          case "session.updated": {
            try {
              console.log("Session updated", {
                id: message?.session?.id,
                model: message?.session?.model,
                voice: message?.session?.audio?.output?.voice,
                turn_detection: message?.session?.audio?.input?.turn_detection,
                instructionsLen:
                  typeof message?.session?.instructions === "string"
                    ? message.session.instructions.length
                    : null,
              });
            } catch (_) {
              console.log("Session updated");
            }

            openaiSessionReady = true;
            flushPendingAudioToOpenAI();

            if (!responseActive && !pendingResponseCreate) {
              const { reason, payload } = buildInitialResponsePayload();
              if (payload) {
                requestResponseCreate(reason, payload);
              } else {
                console.log("Skipping initial response.create (" + reason + ")");
              }
            }

            break;
          }

          case "response.created":
            markResponseActive("response.created");
            break;

          case "response.output_item.added":
          case "response.output_item.created":
          case "conversation.item.added":
          case "conversation.item.created":
            trackAssistantItem(message);
            markResponseActive(message.type);
            break;

          case "response.content_part.added":
          case "response.output_audio_transcript.delta":
          case "response.audio_transcript.delta":
            markResponseActive(message.type);
            break;

          case "response.audio.delta":
          case "response.output_audio.delta": {
            if (suppressOutputAudio && Date.now() >= suppressOutputAudioAtMs) {
              break;
            }

            markResponseActive("output_audio.delta");

            if (!firstAudioLogged) {
              firstAudioLogged = true;
              console.log("<- OpenAI first audio delta");
            }

            const audioBase64 = message.delta || message.audio;
            if (!audioBase64) break;

            const audioChunk = Buffer.from(audioBase64, "base64");
            const audioFrames = processOpenAIAudioChunk(audioChunk);

            audioFrames.forEach((frame) => {
              currentAssistantAudioPlayedMs += 20;

              sendJson(clientWs, {
                type: "audio",
                audio: frame.toString("base64"),
              });
            });

            break;
          }

          case "response.function_call_arguments.done":
            markResponseActive(message.type);
            await handleFunctionCall(message);
            break;

          case "response.done":
            markResponseDone("response.done");
            break;

          case "response.canceled":
          case "response.cancelled":
            markResponseDone("canceled");
            break;

          // Partial/item/content events; never complete the whole response lifecycle here.
          case "response.content_part.done":
          case "response.output_audio.done":
          case "response.audio.done":
          case "response.output_item.done":
          case "conversation.item.done":
            break;

          case "input_audio_buffer.committed":
            committedThisTurn = true;
            suppressOutputAudio = false;
            suppressOutputAudioAtMs = 0;
            break;

          case "input_audio_buffer.speech_started":
            handleBargeIn();
            break;

          case "input_audio_buffer.speech_stopped":
            inSpeech = false;
            appendedBytesSinceCommit = 0;
            break;

          case "response.audio_transcript.done":
          case "response.output_audio_transcript.done":
            if (message.transcript) {
              const agentData = {
                type: "transcript",
                role: "agent",
                text: message.transcript,
              };

              sendJson(clientWs, agentData);
              console.log("Agent transcript:", agentData);
            }
            break;

          case "conversation.item.input_audio_transcription.completed":
            if (message.transcript) {
              const userData = {
                type: "transcript",
                role: "user",
                text: message.transcript,
              };

              sendJson(clientWs, userData);
              console.log("User transcript:", userData);
            }
            break;

          case "conversation.item.input_audio_transcription.failed":
            console.error("User transcript failed:", message.error || message);
            break;

          case "rate_limits.updated":
            break;

          default:
            if (boolEnv("DEBUG_OPENAI_EVENTS", false)) {
              console.log("Received OpenAI message:", message);
            } else {
              console.log("Received message type:", message.type);
            }
            break;
        }
      } catch (error) {
        console.error("Error processing OpenAI WebSocket message:", error);
      }
    });

    ws.on("close", (code, reason) => {
      console.log("OpenAI WebSocket connection closed", {
        code,
        reason: reason ? reason.toString() : "",
      });

      cleanup();
    });

    ws.on("error", (err) => {
      console.error("OpenAI WebSocket error:", err);
      cleanup();
    });
  }

  clientWs.on("message", (data) => {
    try {
      const message = JSON.parse(data);

      switch (message.type) {
        case "init":
          sessionUuid = message.uuid;
          console.log("Session UUID:", sessionUuid);
          initializeOpenAIConnection();
          break;

        case "audio": {
          if (!message.audio) break;

          const audioBuffer = Buffer.from(message.audio, "base64");

          if (!audioBuffer || audioBuffer.length < 2 || audioBuffer.length % 2 !== 0) {
            break;
          }

          if (!openaiSessionReady || !ws || ws.readyState !== WebSocket.OPEN) {
            const MAX_PENDING_AUDIO_CHUNKS = Number(process.env.MAX_PENDING_AUDIO_CHUNKS || 250);

            if (pendingInputAudio8k.length >= MAX_PENDING_AUDIO_CHUNKS) {
              pendingInputAudio8k.shift();
            }

            pendingInputAudio8k.push(audioBuffer);
            break;
          }

          const upsampledAudio = convert8kTo24k(audioBuffer);

          if (!upsampledAudio.length) break;

          appendedBytesSinceCommit += upsampledAudio.length;

          sendJson(ws, {
            type: "input_audio_buffer.append",
            audio: upsampledAudio.toString("base64"),
          });

          break;
        }

        default:
          console.log("Unknown message type from client:", message.type);
          break;
      }
    } catch (error) {
      console.error("Error processing client message:", error);
    }
  });

  clientWs.on("close", () => {
    console.log("Client WebSocket connection closed");
    cleanup();
  });

  clientWs.on("error", (err) => {
    console.error("Client WebSocket error:", err);
    cleanup();
  });

  function cleanup() {
    if (cleanedUp) return;
    cleanedUp = true;

    try {
      clearInterval(heartbeat);
    } catch {}

    try {
      if (downsampler) {
        downsampler.destroy();
        downsampler = null;
      }
    } catch {}

    try {
      if (upsampler) {
        upsampler.destroy();
        upsampler = null;
      }
    } catch {}

    try {
      if (ws && ws.readyState === WebSocket.OPEN) ws.close();
    } catch {}

    try {
      if (clientWs && clientWs.readyState === WebSocket.OPEN) clientWs.close();
    } catch {}

    pendingInputAudio8k = [];
    audioBuffer8k = [];
    responseActive = false;
    pendingResponseCreate = false;
  }
}

process.on("SIGINT", () => {
  console.log("Received SIGINT, shutting down gracefully...");
  process.exit(0);
});

process.on("SIGTERM", () => {
  console.log("Received SIGTERM, shutting down gracefully...");
  process.exit(0);
});

async function startServer() {
  try {
    if (!process.env.OPENAI_API_KEY) {
      throw new Error("OPENAI_API_KEY is required");
    }

    const PORT = process.env.PORT || 6030;

    const wss = new WebSocket.Server({
      port: PORT,
      maxPayload: Number(process.env.WS_MAX_PAYLOAD_BYTES || 1048576),
      perMessageDeflate: false,
    });

    wss.on("connection", (clientWs) => {
      console.log("New client connected");
      handleClientConnection(clientWs);
    });

    wss.on("error", (error) => {
      console.error("WebSocket server error:", error);
    });

    console.log(`OpenAI GA Speech-to-Speech WebSocket server running on port ${PORT}`);
  } catch (error) {
    console.error("Failed to start server:", error);
    process.exit(1);
  }
}

startServer();
