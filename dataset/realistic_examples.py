"""Realistic code examples for production testing."""

# Example 1: Messy data processing code
EXAMPLE_MESSY_DATA_PROCESSING = """
def process_user_records(records):
    '''Process user records from database.'''
    results = []
    
    # Iterate through records
    for i in range(len(records)):
        rec = records[i]
        
        # Skip invalid records
        if rec is None:
            continue
        
        # Calculate score
        score = 0
        if 'age' in rec and rec['age'] != None:
            score += rec['age'] * 0.1
        
        if 'activity' in rec:
            score += rec['activity'] * 2.5
        
        # Normalize
        normalized_score = score / 100.0
        
        results.append({
            'id': rec.get('id', i),
            'score': normalized_score
        })
    
    return results
"""

EXAMPLE_MESSY_DATA_FEATURES = {
    "loop_depth": 1,
    "loop_depth_confidence": 0.95,
    "has_reduction": False,
    "memory_stride": "unknown",  # Dictionary access
    "memory_stride_confidence": 0.3,
    "control_flow_complexity": 4,  # Multiple if statements
    "branch_in_loop": True,
    "dependency_cycles": 0,
    "vector_width_possible": 1,  # Dict operations not vectorizable
    "working_set_bytes": "unknown",
    "working_set_confidence": 0.2,
    "has_aliasing": "unknown",
    "aliasing_confidence": 0.3
}

# Example 2: Scientific computation with defensive code
EXAMPLE_DEFENSIVE_COMPUTATION = """
def calculate_distances(points_a, points_b):
    '''Calculate pairwise distances between point sets.'''
    n = len(points_a)
    m = len(points_b)
    
    # Validate inputs
    if n == 0 or m == 0:
        return []
    
    distances = [[0.0 for _ in range(m)] for _ in range(n)]
    
    # Calculate all pairwise distances
    for i in range(n):
        for j in range(m):
            # Euclidean distance in 3D
            dx = points_a[i][0] - points_b[j][0]
            dy = points_a[i][1] - points_b[j][1]
            dz = points_a[i][2] - points_b[j][2]
            
            dist = (dx*dx + dy*dy + dz*dz) ** 0.5
            distances[i][j] = dist
    
    return distances
"""

EXAMPLE_DEFENSIVE_FEATURES = {
    "loop_depth": 2,
    "loop_depth_confidence": 0.95,
    "has_reduction": False,
    "memory_stride": 1,  # Sequential access
    "memory_stride_confidence": 0.7,
    "control_flow_complexity": 2,
    "branch_in_loop": True,  # Early return check
    "dependency_cycles": 0,
    "vector_width_possible": 4,
    "working_set_bytes": "n*m*8",
    "working_set_confidence": 0.8,
    "has_aliasing": False,
    "aliasing_confidence": 0.6,
    "matrix_shape": ["n", "m"]
}

# Example 3: Multi-pass inefficiency
EXAMPLE_MULTIPASS_INEFFICIENCY = """
def filter_and_aggregate(data, threshold):
    '''Filter data and compute statistics.'''
    # First pass: filter
    filtered = []
    for item in data:
        if item > threshold:
            filtered.append(item)
    
    # Second pass: compute sum
    total = 0.0
    for val in filtered:
        total = total + val
    
    # Third pass: compute mean
    count = len(filtered)
    if count > 0:
        mean = total / count
    else:
        mean = 0.0
    
    return mean
"""

EXAMPLE_MULTIPASS_FEATURES = {
    "loop_depth": 1,
    "loop_depth_confidence": 0.95,
    "has_reduction": True,
    "memory_stride": 1,
    "memory_stride_confidence": 0.9,
    "control_flow_complexity": 3,  # Multiple loops + if
    "branch_in_loop": True,
    "dependency_cycles": 1,  # total accumulation
    "vector_width_possible": 8,
    "working_set_bytes": "n*4",
    "working_set_confidence": 0.7,
    "has_aliasing": False,
    "aliasing_confidence": 0.8
}

# Example 4: Partial optimization opportunity
EXAMPLE_PARTIAL_OPTIMIZATION = """
def image_blur(pixels, width, height):
    '''Apply simple box blur to image.'''
    result = [[0 for _ in range(width)] for _ in range(height)]
    
    # Skip borders for simplicity
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            # Average 3x3 neighborhood
            sum_val = 0
            count = 0
            
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    sum_val += pixels[y + dy][x + dx]
                    count += 1
            
            result[y][x] = sum_val / count
    
    return result
"""

EXAMPLE_PARTIAL_FEATURES = {
    "loop_depth": 4,  # Nested loops
    "loop_depth_confidence": 0.95,
    "has_reduction": True,  # Sum accumulation
    "memory_stride": 1,
    "memory_stride_confidence": 0.6,
    "control_flow_complexity": 1,
    "branch_in_loop": False,
    "dependency_cycles": 2,
    "vector_width_possible": 3,  # Some vectorization possible
    "working_set_bytes": "width*height*4",
    "working_set_confidence": 0.8,
    "has_aliasing": False,
    "aliasing_confidence": 0.7,
    "matrix_shape": ["height", "width"]
}

# Example 5: Code that should NOT be optimized (too short)
EXAMPLE_TOO_SHORT = """
def add(a, b):
    return a + b
"""

EXAMPLE_TOO_SHORT_FEATURES = {
    "loop_depth": 0,
    "loop_depth_confidence": 1.0,
    "has_reduction": False,
    "memory_stride": "n/a",
    "control_flow_complexity": 0
}

# Example 6: Code that should NOT be optimized (side effects)
EXAMPLE_SIDE_EFFECTS = """
def process_and_save(items):
    '''Process items and save to database.'''
    for item in items:
        # Complex processing
        processed = transform(item)
        
        # Side effect: save to database
        save_to_database(processed)
        
        # Side effect: log event
        log_event(f"Processed {item}")
    
    return len(items)
"""

EXAMPLE_SIDE_EFFECTS_FEATURES = {
    "loop_depth": 1,
    "loop_depth_confidence": 0.95,
    "has_reduction": False,
    "has_side_effects": True,  # Critical!
    "side_effects_confidence": 0.9,
    "memory_stride": 1,
    "memory_stride_confidence": 0.8,
    "control_flow_complexity": 1,
    "branch_in_loop": False
}

# Example 7: Already optimized code (NumPy)
EXAMPLE_ALREADY_OPTIMIZED = """
import numpy as np

def matrix_multiply(A, B):
    '''Matrix multiplication using NumPy.'''
    return np.dot(A, B)
"""

EXAMPLE_ALREADY_OPTIMIZED_FEATURES = {
    "loop_depth": 0,
    "loop_depth_confidence": 1.0,
    "has_reduction": False,
    "uses_numpy": True,  # Already vectorized
    "numpy_confidence": 1.0,
    "memory_stride": "n/a"
}

# Example 8: Complex business logic (too risky)
EXAMPLE_TOO_COMPLEX = """
def complex_pricing_logic(customer, items, discounts, promotions):
    '''Calculate final price with all business rules.'''
    total = 0.0
    
    for item in items:
        base_price = item['price']
        
        # Apply tiered discounts
        if customer['tier'] == 'gold':
            if item['category'] == 'electronics':
                base_price *= 0.85
            else:
                base_price *= 0.90
        elif customer['tier'] == 'silver':
            if item['category'] == 'electronics':
                base_price *= 0.90
            else:
                base_price *= 0.95
        
        # Apply promotions
        for promo in promotions:
            if promo['type'] == 'percent' and item['id'] in promo['items']:
                base_price *= (1 - promo['amount'])
            elif promo['type'] == 'fixed' and item['category'] in promo['categories']:
                base_price -= promo['amount']
        
        # Apply quantity discounts
        if item['quantity'] >= 10:
            base_price *= 0.95
        elif item['quantity'] >= 5:
            base_price *= 0.97
        
        total += base_price * item['quantity']
    
    # Apply discounts
    for discount in discounts:
        if discount['type'] == 'cart_total' and total >= discount['min']:
            total -= discount['amount']
    
    return max(0.0, total)
"""

EXAMPLE_TOO_COMPLEX_FEATURES = {
    "loop_depth": 2,
    "loop_depth_confidence": 0.95,
    "has_reduction": True,
    "control_flow_complexity": 45,  # Very high!
    "complexity_confidence": 0.9,
    "branch_in_loop": True,
    "memory_stride": "unknown",
    "working_set_bytes": "unknown"
}

# Example 9: Realistic optimization target (good candidate)
EXAMPLE_GOOD_CANDIDATE = """
def compute_moving_average(data, window_size):
    '''Compute moving average with fixed window.'''
    n = len(data)
    result = []
    
    for i in range(n - window_size + 1):
        # Calculate average of window
        total = 0.0
        for j in range(window_size):
            total += data[i + j]
        
        avg = total / window_size
        result.append(avg)
    
    return result
"""

EXAMPLE_GOOD_CANDIDATE_FEATURES = {
    "loop_depth": 2,
    "loop_depth_confidence": 0.95,
    "has_reduction": True,
    "memory_stride": 1,
    "memory_stride_confidence": 0.9,
    "control_flow_complexity": 1,
    "branch_in_loop": False,
    "dependency_cycles": 1,
    "vector_width_possible": 8,
    "working_set_bytes": "n*4",
    "working_set_confidence": 0.9,
    "has_aliasing": False,
    "aliasing_confidence": 0.9
}

# Example 10: Mixed types (challenging for optimization)
EXAMPLE_MIXED_TYPES = """
def process_mixed_data(records):
    '''Process records with mixed types.'''
    results = []
    
    for record in records:
        if isinstance(record, dict):
            value = record.get('value', 0)
        elif isinstance(record, list):
            value = sum(record)
        elif isinstance(record, (int, float)):
            value = record
        else:
            value = 0
        
        results.append(value * 2)
    
    return results
"""

EXAMPLE_MIXED_TYPES_FEATURES = {
    "loop_depth": 1,
    "loop_depth_confidence": 0.95,
    "has_reduction": False,
    "has_type_dispatch": True,  # Multiple isinstance checks
    "type_dispatch_confidence": 0.95,
    "memory_stride": "unknown",  # Mixed access patterns
    "memory_stride_confidence": 0.2,
    "control_flow_complexity": 5,
    "branch_in_loop": True,
    "vector_width_possible": 1  # Can't vectorize mixed types
}


# Collection of all examples
ALL_REALISTIC_EXAMPLES = [
    {
        "id": "messy_data_001",
        "name": "Messy Data Processing",
        "code": EXAMPLE_MESSY_DATA_PROCESSING,
        "features": EXAMPLE_MESSY_DATA_FEATURES,
        "should_optimize": True,
        "best_strategy": "dead_code_elimination",
        "expected_improvement": "10-20%",
        "notes": "Dictionary operations prevent vectorization. Focus on eliminating redundant lookups."
    },
    {
        "id": "defensive_comp_001",
        "name": "Defensive Scientific Computation",
        "code": EXAMPLE_DEFENSIVE_COMPUTATION,
        "features": EXAMPLE_DEFENSIVE_FEATURES,
        "should_optimize": True,
        "best_strategy": "tiling",
        "expected_improvement": "20-40%",
        "notes": "Nested loop with stride-1. Tiling helps cache locality. Keep safety checks."
    },
    {
        "id": "multipass_001",
        "name": "Multi-Pass Inefficiency",
        "code": EXAMPLE_MULTIPASS_INEFFICIENCY,
        "features": EXAMPLE_MULTIPASS_FEATURES,
        "should_optimize": True,
        "best_strategy": "loop_fusion",
        "expected_improvement": "30-50%",
        "notes": "Three passes can be fused into single pass. Reduce memory traffic."
    },
    {
        "id": "partial_opt_001",
        "name": "Partial Optimization Opportunity",
        "code": EXAMPLE_PARTIAL_OPTIMIZATION,
        "features": EXAMPLE_PARTIAL_FEATURES,
        "should_optimize": True,
        "best_strategy": "tiling",
        "expected_improvement": "15-30%",
        "notes": "4-level nesting challenging. Focus on outermost 2 loops only."
    },
    {
        "id": "too_short_001",
        "name": "Too Short to Optimize",
        "code": EXAMPLE_TOO_SHORT,
        "features": EXAMPLE_TOO_SHORT_FEATURES,
        "should_optimize": False,
        "best_strategy": None,
        "expected_improvement": "0%",
        "notes": "Code too short. Optimization overhead not worth it."
    },
    {
        "id": "side_effects_001",
        "name": "Side Effects Present",
        "code": EXAMPLE_SIDE_EFFECTS,
        "features": EXAMPLE_SIDE_EFFECTS_FEATURES,
        "should_optimize": False,
        "best_strategy": None,
        "expected_improvement": "0%",
        "notes": "Side effects make reordering unsafe. Skip optimization."
    },
    {
        "id": "already_opt_001",
        "name": "Already Optimized (NumPy)",
        "code": EXAMPLE_ALREADY_OPTIMIZED,
        "features": EXAMPLE_ALREADY_OPTIMIZED_FEATURES,
        "should_optimize": False,
        "best_strategy": None,
        "expected_improvement": "0%",
        "notes": "NumPy already uses optimized BLAS. No room for improvement."
    },
    {
        "id": "too_complex_001",
        "name": "Too Complex for 2B Model",
        "code": EXAMPLE_TOO_COMPLEX,
        "features": EXAMPLE_TOO_COMPLEX_FEATURES,
        "should_optimize": False,
        "best_strategy": None,
        "expected_improvement": "0%",
        "notes": "Cyclomatic complexity = 45. Too risky for small model."
    },
    {
        "id": "good_candidate_001",
        "name": "Good Optimization Candidate",
        "code": EXAMPLE_GOOD_CANDIDATE,
        "features": EXAMPLE_GOOD_CANDIDATE_FEATURES,
        "should_optimize": True,
        "best_strategy": "sliding_window",
        "expected_improvement": "40-60%",
        "notes": "Classic sliding window pattern. Can eliminate inner loop entirely."
    },
    {
        "id": "mixed_types_001",
        "name": "Mixed Types (Challenging)",
        "code": EXAMPLE_MIXED_TYPES,
        "features": EXAMPLE_MIXED_TYPES_FEATURES,
        "should_optimize": False,
        "best_strategy": "dead_code_elimination",
        "expected_improvement": "5-10%",
        "notes": "Type dispatch prevents vectorization. Minor DCE possible but low value."
    }
]


def get_example_by_id(example_id: str):
    """Retrieve example by ID."""
    for ex in ALL_REALISTIC_EXAMPLES:
        if ex['id'] == example_id:
            return ex
    return None


def get_optimizable_examples():
    """Get only examples that should be optimized."""
    return [ex for ex in ALL_REALISTIC_EXAMPLES if ex['should_optimize']]


def get_skip_examples():
    """Get examples that should be skipped."""
    return [ex for ex in ALL_REALISTIC_EXAMPLES if not ex['should_optimize']]
