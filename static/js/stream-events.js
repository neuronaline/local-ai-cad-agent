// Names of the server-sent events, for the page (stream-client.js) and the shared
// worker (stream-worker.js). An event that is missing here is never delivered.
self.CAD_STREAM_EVENTS = [
  'agent_status',
  'question',
  'agent_stream_reset',
  'agent_reasoning_delta',
  'agent_content_delta',
  'agent_tool_delta',
  'agent_stream_end',
  'agent_message',
  'agent_usage',
  'tool_status',
  'preview_updated',
  'revision_updated',
  'agent_error',
  'llm_fallback',
  'agent_stopped',
  'export_ready',
  'conversation_reset',
  'user_message',
  'project_created',
  'project_deleted',
  'project_renamed',
  'reflection_notice',
  'stream_reset',
];

// Delivered to every subscriber, whatever its project.
self.CAD_GLOBAL_EVENTS = [
  'project_created',
  'project_deleted',
  'project_renamed',
  'stream_reset',
];
