# Halcyon Tools Setup

This project is configured to work with Halcyon intelligence tools.

## Available Tools
- `halcyon_playwright_test` - Browser testing with token optimization
- `halcyon_query_similar` - Find similar debugging sessions
- `halcyon_docker_logs` - Filtered Docker log analysis
- `halcyon_record_solution` - Log solutions for future reference

## Getting Started
1. Ensure Halcyon Intelligence API is running:
   ```bash
   # In Halcyon project directory
   HALCYON_API_KEY=halcyon-dev-key-2024 python3 -m halcyon_intelligence.intelligence_api
   ```

2. Verify tools work:
   ```bash
   # Test tool access (should return results, not auth errors)
   # This will be available in Claude Code MCP tools
   ```

## Configuration
- MCP configuration: `.halcyon-mcp-config.json`
- API key: `halcyon-dev-key-2024` (development default)

For production use, set your own API key in the config file.
