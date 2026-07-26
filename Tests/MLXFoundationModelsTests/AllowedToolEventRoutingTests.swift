// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

/// Covers how the allowed-tool path routes router events to the channel.
///
/// `.response` and `.reasoning` arrive from `AllowedToolOutputRouter` with the
/// same guarantees — both are already classified and protocol-sanitized — so
/// both must be returned for incremental emission, in the order the model
/// produced them. The one exception is the schema path, where this generation
/// is only a probe and its prose is regenerated under the grammar; there
/// response text is accumulated but withheld.
@Suite("Allowed-tool event routing")
struct AllowedToolEventRoutingTests {

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func toolCall(_ name: String) -> MLXLMCommon.ToolCall {
        MLXLMCommon.ToolCall(function: .init(name: name, arguments: [:]), id: name)
    }

    @Test("response and reasoning are returned for emission in model order")
    func streamsBothDestinationsInOrder() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        var result = MLXLanguageModel.Executor.AllowedToolGenerationResult()
        let chunks = MLXLanguageModel.Executor.consumeAllowedEvents(
            [.reasoning("thinking "), .response("Checking "), .response("the clock.")],
            streamResponse: true,
            result: &result)

        #expect(chunks.map(\.text) == ["thinking ", "Checking ", "the clock."])
        #expect(chunks.map(\.destination) == [.reasoning, .response, .response])
        #expect(result.responseText == "Checking the clock.")
    }

    @Test("response is withheld when streaming is gated, but still accumulated")
    func withholdsResponseWhenGated() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        var result = MLXLanguageModel.Executor.AllowedToolGenerationResult()
        let chunks = MLXLanguageModel.Executor.consumeAllowedEvents(
            [.reasoning("thinking "), .response("probe prose")],
            streamResponse: false,
            result: &result)

        // Reasoning still streams; only response is held back.
        #expect(chunks.map(\.text) == ["thinking "])
        #expect(chunks.map(\.destination) == [.reasoning])
        // The schema path needs the full text to know the model answered
        // instead of calling a tool.
        #expect(result.responseText == "probe prose")
    }

    @Test("tool calls are collected, never returned as text")
    func collectsToolCallsWithoutEmittingText() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        var result = MLXLanguageModel.Executor.AllowedToolGenerationResult()
        let chunks = MLXLanguageModel.Executor.consumeAllowedEvents(
            [.response("Checking. "), .toolCall(toolCall("get_current_time"))],
            streamResponse: true,
            result: &result)

        #expect(chunks.map(\.text) == ["Checking. "])
        #expect(result.toolCalls.map(\.function.name) == ["get_current_time"])
    }

    /// Prose the model emits before a tool call is real response text, not a
    /// discarded artifact: it is streamed as produced, so it also lands in the
    /// transcript and survives into the continuation round.
    @Test("prose preceding a tool call is emitted rather than dropped")
    func emitsProsePrecedingToolCall() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        var result = MLXLanguageModel.Executor.AllowedToolGenerationResult()
        let chunks = MLXLanguageModel.Executor.consumeAllowedEvents(
            [.response("Checking the clock."), .toolCall(toolCall("get_current_time"))],
            streamResponse: true,
            result: &result)

        #expect(chunks.contains { $0.destination == .response && $0.text == "Checking the clock." })
        #expect(!result.toolCalls.isEmpty)
    }
}

#endif
