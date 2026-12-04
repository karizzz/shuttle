package gateway

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"sync"
)

// BackendTarget represents a target LLM model and its routing weight.
type BackendTarget struct {
	Model    string `json:"model"`              // The backend model name (e.g. "gpt-4o-prod")
	Weight   int    `json:"weight"`             // Traffic weight (e.g. 90 for 90%). Sum of weights for all primaries in a route must be > 0.
	Provider string `json:"provider,omitempty"` // LLM provider: "openai", "mock". Defaults to "mock" if omitted.
}

// GetProvider returns the provider for this target, defaulting to "mock" if unset.
func (bt BackendTarget) GetProvider() string {
	if bt.Provider == "" {
		return "mock"
	}
	return bt.Provider
}

// ShadowTarget represents a target LLM model that receives mirrored traffic.
type ShadowTarget struct {
	Model      string  `json:"model"`       // The backend model name to mirror requests to
	SampleRate float64 `json:"sample_rate"` // Probability of shadowing this request (0.0 to 1.0)
}

// RouteRule contains the primary routing targets and the shadow mirroring targets.
type RouteRule struct {
	Primaries []BackendTarget `json:"primaries"`
	Shadows   []ShadowTarget  `json:"shadows"`
}

// Config maps virtual route keys (e.g. "customer-support") to routing rules.
type Config map[string]RouteRule

// ConfigManager handles thread-safe operations on routing configs and handles serialization.
type ConfigManager struct {
	mu       sync.RWMutex
	filePath string
	config   Config
}

// NewConfigManager initializes a manager with the given config file path.
func NewConfigManager(filePath string) (*ConfigManager, error) {
	cm := &ConfigManager{
		filePath: filePath,
		config:   make(Config),
	}

	// Try loading the config if file exists, otherwise write a default config.
	if _, err := os.Stat(filePath); err == nil {
		if err := cm.Load(); err != nil {
			return nil, fmt.Errorf("failed to load config file: %v", err)
		}
	} else {
		// Set default fallback demo config
		cm.config["customer-support"] = RouteRule{
			Primaries: []BackendTarget{
				{Model: "gpt-4o-prod", Weight: 90},
				{Model: "gpt-4o-canary", Weight: 10},
			},
			Shadows: []ShadowTarget{
				{Model: "claude-3-haiku-shadow", SampleRate: 1.0}, // Shadow 100% of traffic
			},
		}
		// Safe to call save() directly here: no concurrent access during initialization.
		if err := cm.save(); err != nil {
			return nil, fmt.Errorf("failed to save default config file: %v", err)
		}
	}

	return cm, nil
}

// Load re-reads config from disk.
func (cm *ConfigManager) Load() error {
	cm.mu.Lock()
	defer cm.mu.Unlock()

	data, err := os.ReadFile(cm.filePath)
	if err != nil {
		return err
	}

	var newConfig Config
	if err := json.Unmarshal(data, &newConfig); err != nil {
		return err
	}

	seenProviders := make(map[string]string)
	for routeKey, rule := range newConfig {
		for _, primary := range rule.Primaries {
			provider := primary.GetProvider()
			if provider != "mock" && provider != "openai" {
				return fmt.Errorf("unsupported provider '%s' for model '%s' in route '%s' (supported: mock, openai)", provider, primary.Model, routeKey)
			}
			if prev, exists := seenProviders[primary.Model]; exists && prev != provider {
				return fmt.Errorf("conflicting providers for model '%s': '%s' vs '%s'", primary.Model, prev, provider)
			}
			seenProviders[primary.Model] = provider
		}
	}

	cm.config = newConfig
	return nil
}

// Save is the public, thread-safe method to persist the current config to disk.
func (cm *ConfigManager) Save() error {
	cm.mu.Lock()
	defer cm.mu.Unlock()
	return cm.save()
}

// save is the internal method that writes config to disk.
// IMPORTANT: The caller MUST hold cm.mu before calling this method.
func (cm *ConfigManager) save() error {
	data, err := json.MarshalIndent(cm.config, "", "  ")
	if err != nil {
		return err
	}

	return os.WriteFile(cm.filePath, data, 0644)
}

func cloneRouteRule(r RouteRule) RouteRule {
	return RouteRule{
		Primaries: slices.Clone(r.Primaries),
		Shadows:   slices.Clone(r.Shadows),
	}
}

// GetRouteRule returns a deep-copied snapshot of the routing rules for a given route key.
func (cm *ConfigManager) GetRouteRule(routeKey string) (RouteRule, bool) {
	cm.mu.RLock()
	defer cm.mu.RUnlock()

	rule, exists := cm.config[routeKey]
	if !exists {
		return RouteRule{}, false
	}
	return cloneRouteRule(rule), true
}

// HasRoutes returns true if the config has at least one route configured.
func (cm *ConfigManager) HasRoutes() bool {
	cm.mu.RLock()
	defer cm.mu.RUnlock()
	return len(cm.config) > 0
}

// GetAllRouteRules returns a deep-copied snapshot of all route rules, keyed by route name.
func (cm *ConfigManager) GetAllRouteRules() map[string]RouteRule {
	cm.mu.RLock()
	defer cm.mu.RUnlock()

	snapshot := make(map[string]RouteRule, len(cm.config))
	for k, v := range cm.config {
		snapshot[k] = cloneRouteRule(v)
	}
	return snapshot
}

// UpdateCanaryWeight dynamically updates the weight of a primary target and saves the config.
// E.g. UpdateCanaryWeight("customer-support", "gpt-4o-canary", 0) -> drops canary traffic to 0.
//
// NOTE: The weight rebalancing logic currently assumes a 2-model primary setup (e.g. prod + canary).
// For routes with 3+ primaries, this function should be extended to distribute remaining weight
// proportionally across all other models instead of assigning 100 - newWeight to each.
func (cm *ConfigManager) UpdateCanaryWeight(routeKey string, modelName string, newWeight int) error {
	cm.mu.Lock()
	defer cm.mu.Unlock()

	rule, exists := cm.config[routeKey]
	if !exists {
		return fmt.Errorf("route key %s not found", routeKey)
	}

	// Find the model in primaries and update it
	found := false
	targetIndex := -1
	for i, primary := range rule.Primaries {
		if primary.Model == modelName {
			rule.Primaries[i].Weight = newWeight
			targetIndex = i
			found = true
			break
		}
	}

	if !found {
		return fmt.Errorf("model %s not found in primaries for route %s", modelName, routeKey)
	}

	// Adjust the other primary models so weights remain balanced.
	// Rollback: if we drop candidate to 0, restore production model(s) to 100%.
	if newWeight == 0 {
		for i := range rule.Primaries {
			if rule.Primaries[i].Model != modelName {
				rule.Primaries[i].Weight = 100
			}
		}
	} else if newWeight == 100 {
		// Promotion: if we promote candidate to 100%, drop all others to 0%.
		for i := range rule.Primaries {
			if rule.Primaries[i].Model != modelName {
				rule.Primaries[i].Weight = 0
			}
		}
	} else {
		// General case: assumes 2-model split. Sets the other model to (100 - newWeight).
		for i := range rule.Primaries {
			if i != targetIndex {
				rule.Primaries[i].Weight = 100 - newWeight
				if rule.Primaries[i].Weight < 0 {
					rule.Primaries[i].Weight = 0
				}
			}
		}
	}

	cm.config[routeKey] = rule
	return cm.save()
}
