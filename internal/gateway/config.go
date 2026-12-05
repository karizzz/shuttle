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

// UpdateCanaryWeight sets modelName's weight and splits the remaining 100-newWeight across the
// other primaries in proportion to their current weights, then saves the config.
// Integer rounding leftovers go to the highest-weight peer (first in config order on a tie),
// so weights always sum to 100. Peers at 0 stay at 0, with one exception: if every other
// primary is at 0, the first of them in config order takes the whole remainder.
// Callers pass 0 <= newWeight <= 100. On a single-primary route only that model's weight changes.
//
// Weights change in memory before the save, so a rollback takes effect even when the config
// file cannot be written. In that case the returned error says the change was not persisted.
func (cm *ConfigManager) UpdateCanaryWeight(routeKey string, modelName string, newWeight int) error {
	cm.mu.Lock()
	defer cm.mu.Unlock()

	rule, exists := cm.config[routeKey]
	if !exists {
		return fmt.Errorf("route key %s not found", routeKey)
	}
	primaries := rule.Primaries
	target := slices.IndexFunc(primaries, func(p BackendTarget) bool { return p.Model == modelName })
	if target < 0 {
		return fmt.Errorf("model %s not found in primaries for route %s", modelName, routeKey)
	}
	primaries[target].Weight = newWeight

	remaining := 100 - newWeight
	peerTotal, firstPeer, largestPeer := 0, -1, -1
	for i, p := range primaries {
		if i == target {
			continue
		}
		if firstPeer < 0 {
			firstPeer = i
		}
		if largestPeer < 0 || p.Weight > primaries[largestPeer].Weight {
			largestPeer = i
		}
		peerTotal += p.Weight
	}

	switch {
	case firstPeer < 0:
		// Single-primary route: no peers to rebalance.
	case peerTotal == 0:
		primaries[firstPeer].Weight = remaining
	default:
		assigned := 0
		for i := range primaries {
			if i == target {
				continue
			}
			primaries[i].Weight = primaries[i].Weight * remaining / peerTotal
			assigned += primaries[i].Weight
		}
		primaries[largestPeer].Weight += remaining - assigned
	}

	if err := cm.save(); err != nil {
		return fmt.Errorf("weights for route %s updated in memory but not persisted: %w", routeKey, err)
	}
	return nil
}
