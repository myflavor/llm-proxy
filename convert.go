package main

// applyExtraParams merges Provider ExtraParams into a request body map.
func applyExtraParams(req map[string]interface{}, extra map[string]interface{}) {
	for k, v := range extra {
		req[k] = v
	}
}

// toolInputOrEmpty returns an empty object when input is nil.
// Anthropic requires tool_use.input to be an object, never null.
func toolInputOrEmpty(input map[string]interface{}) map[string]interface{} {
	if input == nil {
		return map[string]interface{}{}
	}
	return input
}
