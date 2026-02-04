"""
Workload Generator
Generates synthetic database workload for testing and training
"""

import random
import time
from datetime import datetime, timedelta
from typing import List, Tuple
import mysql.connector
from sqlalchemy import create_engine, text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WorkloadGenerator:
    """Generates realistic database workload for testing"""
    
    def __init__(self, host: str, port: int, database: str, user: str, password: str):
        """Initialize workload generator"""
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        
        connection_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
        self.engine = create_engine(connection_string)
        
        logger.info(f"Initialized WorkloadGenerator for {host}:{port}/{database}")
    
    def generate_customers(self, num_customers: int = 10000) -> None:
        """
        Generate random customer data
        
        Args:
            num_customers: Number of customers to generate
        """
        logger.info(f"Generating {num_customers} customers...")
        
        cities = ['Paris', 'London', 'New York', 'Tokyo', 'Berlin', 'Madrid', 'Rome', 'Sydney']
        countries = ['France', 'UK', 'USA', 'Japan', 'Germany', 'Spain', 'Italy', 'Australia']
        
        batch_size = 1000
        for i in range(0, num_customers, batch_size):
            batch = min(batch_size, num_customers - i)
            values = []
            
            for j in range(batch):
                idx = i + j
                city = random.choice(cities)
                country = random.choice(countries)
                
                values.append(f"""(
                    'Customer{idx}',
                    'User{idx}',
                    'customer{idx}@example.com',
                    '+1-555-{idx:07d}',
                    '{idx} Main Street',
                    '{city}',
                    '{country}',
                    '{idx % 100000:05d}',
                    NOW() - INTERVAL {random.randint(1, 365)} DAY,
                    NOW() - INTERVAL {random.randint(1, 30)} DAY,
                    {random.randint(0, 50)},
                    {random.uniform(0, 10000):.2f}
                )""")
            
            query = f"""
                INSERT INTO customers 
                (first_name, last_name, email, phone, address, city, country, postal_code,
                 registration_date, last_login, total_orders, total_spent)
                VALUES {','.join(values)}
            """
            
            try:
                with self.engine.connect() as conn:
                    conn.execute(text(query))
                    conn.commit()
                logger.info(f"Inserted {i + batch}/{num_customers} customers")
            except Exception as e:
                logger.error(f"Error inserting customers batch {i}: {e}")
        
        logger.info(f"Completed generating {num_customers} customers")
    
    def generate_products(self, num_products: int = 1000) -> None:
        """
        Generate random product data
        
        Args:
            num_products: Number of products to generate
        """
        logger.info(f"Generating {num_products} products...")
        
        categories = list(range(1, 9))  # Assuming 8 categories exist
        suppliers = ['Tech Corp', 'Fashion Inc', 'Book World', 'Garden Supply', 'Electronics Ltd']
        
        batch_size = 500
        for i in range(0, num_products, batch_size):
            batch = min(batch_size, num_products - i)
            values = []
            
            for j in range(batch):
                idx = i + j
                category_id = random.choice(categories)
                supplier = random.choice(suppliers)
                price = random.uniform(9.99, 999.99)
                stock = random.randint(0, 500)
                
                values.append(f"""(
                    'Product {idx}',
                    {category_id},
                    'Description for product {idx}',
                    {price:.2f},
                    {stock},
                    '{supplier}',
                    {random.choice(['TRUE', 'FALSE'])}
                )""")
            
            query = f"""
                INSERT INTO products 
                (product_name, category_id, description, price, stock_quantity, supplier, is_active)
                VALUES {','.join(values)}
            """
            
            try:
                with self.engine.connect() as conn:
                    conn.execute(text(query))
                    conn.commit()
                logger.info(f"Inserted {i + batch}/{num_products} products")
            except Exception as e:
                logger.error(f"Error inserting products batch {i}: {e}")
        
        logger.info(f"Completed generating {num_products} products")
    
    def generate_orders(self, num_orders: int = 50000) -> None:
        """
        Generate random order data with items
        
        Args:
            num_orders: Number of orders to generate
        """
        logger.info(f"Generating {num_orders} orders...")
        
        # Get customer and product IDs
        with self.engine.connect() as conn:
            customer_ids = [row[0] for row in conn.execute(text("SELECT customer_id FROM customers LIMIT 10000"))]
            product_ids = [row[0] for row in conn.execute(text("SELECT product_id FROM products LIMIT 1000"))]
        
        if not customer_ids or not product_ids:
            logger.error("No customers or products found. Generate them first!")
            return
        
        statuses = ['pending', 'processing', 'shipped', 'delivered', 'cancelled']
        payment_methods = ['credit_card', 'debit_card', 'paypal', 'bank_transfer']
        
        for i in range(num_orders):
            try:
                customer_id = random.choice(customer_ids)
                status = random.choice(statuses)
                payment_method = random.choice(payment_methods)
                order_date = datetime.now() - timedelta(days=random.randint(0, 365))
                
                # Insert order
                order_query = text("""
                    INSERT INTO orders 
                    (customer_id, order_date, total_amount, status, shipping_address, 
                     shipping_city, shipping_country, payment_method)
                    VALUES 
                    (:customer_id, :order_date, :total_amount, :status, :shipping_address,
                     :shipping_city, :shipping_country, :payment_method)
                """)
                
                total_amount = 0
                with self.engine.connect() as conn:
                    result = conn.execute(order_query, {
                        'customer_id': customer_id,
                        'order_date': order_date,
                        'total_amount': 0,  # Will update after items
                        'status': status,
                        'shipping_address': f'{i} Shipping Street',
                        'shipping_city': 'City',
                        'shipping_country': 'Country',
                        'payment_method': payment_method
                    })
                    order_id = result.lastrowid
                    
                    # Add 1-5 items to the order
                    num_items = random.randint(1, 5)
                    for _ in range(num_items):
                        product_id = random.choice(product_ids)
                        quantity = random.randint(1, 5)
                        unit_price = random.uniform(10, 500)
                        subtotal = quantity * unit_price
                        total_amount += subtotal
                        
                        item_query = text("""
                            INSERT INTO order_items 
                            (order_id, product_id, quantity, unit_price, subtotal)
                            VALUES 
                            (:order_id, :product_id, :quantity, :unit_price, :subtotal)
                        """)
                        
                        conn.execute(item_query, {
                            'order_id': order_id,
                            'product_id': product_id,
                            'quantity': quantity,
                            'unit_price': unit_price,
                            'subtotal': subtotal
                        })
                    
                    # Update order total
                    update_query = text("""
                        UPDATE orders SET total_amount = :total_amount WHERE order_id = :order_id
                    """)
                    conn.execute(update_query, {'total_amount': total_amount, 'order_id': order_id})
                    conn.commit()
                
                if (i + 1) % 1000 == 0:
                    logger.info(f"Generated {i + 1}/{num_orders} orders")
                    
            except Exception as e:
                logger.error(f"Error generating order {i}: {e}")
        
        logger.info(f"Completed generating {num_orders} orders")
    
    def run_query_workload(self, num_queries: int = 100, slow_query_ratio: float = 0.2) -> List[Tuple[str, float]]:
        """
        Run a mix of fast and slow queries to simulate workload
        
        Args:
            num_queries: Number of queries to run
            slow_query_ratio: Ratio of queries that should be slow (0.0 to 1.0)
            
        Returns:
            List of (query, execution_time) tuples
        """
        logger.info(f"Running workload with {num_queries} queries...")
        
        results = []
        
        # Define query templates (fast queries)
        fast_queries = [
            "SELECT * FROM customers WHERE customer_id = {id}",
            "SELECT * FROM products WHERE product_id = {id}",
            "SELECT * FROM orders WHERE order_id = {id}",
            "SELECT COUNT(*) FROM customers",
            "SELECT COUNT(*) FROM products WHERE price < 100",
        ]
        
        # Define slow query templates (no indexes, complex joins)
        slow_queries = [
            "SELECT * FROM customers WHERE first_name LIKE '%Customer%'",
            "SELECT * FROM orders WHERE shipping_city = 'Paris' AND status = 'delivered'",
            """SELECT c.*, COUNT(o.order_id) as order_count 
               FROM customers c 
               LEFT JOIN orders o ON c.customer_id = o.customer_id 
               GROUP BY c.customer_id 
               ORDER BY order_count DESC""",
            """SELECT p.*, AVG(oi.unit_price) as avg_price
               FROM products p
               JOIN order_items oi ON p.product_id = oi.product_id
               GROUP BY p.product_id
               HAVING avg_price > 50""",
            """SELECT c.customer_id, c.first_name, o.order_id, oi.product_id
               FROM customers c
               JOIN orders o ON c.customer_id = o.customer_id
               JOIN order_items oi ON o.order_id = oi.order_id
               WHERE c.city = 'London' AND o.status != 'cancelled'""",
        ]
        
        for i in range(num_queries):
            # Decide if this should be a slow query
            if random.random() < slow_query_ratio:
                query_template = random.choice(slow_queries)
            else:
                query_template = random.choice(fast_queries)
            
            # Format query with random ID
            query = query_template.format(id=random.randint(1, 1000))
            
            # Execute and time the query
            try:
                start_time = time.time()
                with self.engine.connect() as conn:
                    conn.execute(text(query))
                execution_time = time.time() - start_time
                
                results.append((query, execution_time))
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Executed {i + 1}/{num_queries} queries")
                
                # Small delay between queries
                time.sleep(random.uniform(0.01, 0.1))
                
            except Exception as e:
                logger.error(f"Error executing query {i}: {e}")
        
        logger.info(f"Completed running {num_queries} queries")
        return results
    
    def close(self):
        """Close database connection"""
        self.engine.dispose()
        logger.info("Closed workload generator connection")


if __name__ == "__main__":
    from configs.config import config
    
    generator = WorkloadGenerator(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        database=config.MYSQL_DATABASE,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD
    )
    
    # Generate test data
    generator.generate_customers(num_customers=5000)
    generator.generate_products(num_products=500)
    generator.generate_orders(num_orders=10000)
    
    # Run workload
    results = generator.run_query_workload(num_queries=50, slow_query_ratio=0.3)
    
    # Print statistics
    execution_times = [r[1] for r in results]
    print(f"\nWorkload Statistics:")
    print(f"Total queries: {len(results)}")
    print(f"Average execution time: {sum(execution_times) / len(execution_times):.4f}s")
    print(f"Max execution time: {max(execution_times):.4f}s")
    print(f"Min execution time: {min(execution_times):.4f}s")
    
    generator.close()
