-- SADOP Database Initialization Script
-- This script creates the necessary tables and initial data

USE sadop_db;

-- Create tables for a simulated e-commerce system
CREATE TABLE IF NOT EXISTS customers (
    customer_id INT AUTO_INCREMENT PRIMARY KEY,
    first_name VARCHAR(50) NOT NULL,
    last_name VARCHAR(50) NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    phone VARCHAR(20),
    address VARCHAR(255),
    city VARCHAR(50),
    country VARCHAR(50),
    postal_code VARCHAR(20),
    registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP NULL,
    total_orders INT DEFAULT 0,
    total_spent DECIMAL(10, 2) DEFAULT 0.00
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS categories (
    category_id INT AUTO_INCREMENT PRIMARY KEY,
    category_name VARCHAR(100) NOT NULL,
    parent_category_id INT NULL,
    description TEXT,
    FOREIGN KEY (parent_category_id) REFERENCES categories(category_id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS products (
    product_id INT AUTO_INCREMENT PRIMARY KEY,
    product_name VARCHAR(200) NOT NULL,
    category_id INT,
    description TEXT,
    price DECIMAL(10, 2) NOT NULL,
    stock_quantity INT DEFAULT 0,
    supplier VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE,
    FOREIGN KEY (category_id) REFERENCES categories(category_id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS orders (
    order_id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id INT NOT NULL,
    order_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    total_amount DECIMAL(10, 2) NOT NULL,
    status ENUM('pending', 'processing', 'shipped', 'delivered', 'cancelled') DEFAULT 'pending',
    shipping_address VARCHAR(255),
    shipping_city VARCHAR(50),
    shipping_country VARCHAR(50),
    payment_method VARCHAR(50),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id INT AUTO_INCREMENT PRIMARY KEY,
    order_id INT NOT NULL,
    product_id INT NOT NULL,
    quantity INT NOT NULL,
    unit_price DECIMAL(10, 2) NOT NULL,
    subtotal DECIMAL(10, 2) NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS reviews (
    review_id INT AUTO_INCREMENT PRIMARY KEY,
    product_id INT NOT NULL,
    customer_id INT NOT NULL,
    rating INT CHECK (rating BETWEEN 1 AND 5),
    review_text TEXT,
    review_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    helpful_count INT DEFAULT 0,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS server_logs (
    log_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    log_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    log_level ENUM('INFO', 'WARNING', 'ERROR', 'CRITICAL') DEFAULT 'INFO',
    component VARCHAR(100),
    message TEXT,
    user_id INT NULL,
    ip_address VARCHAR(45),
    INDEX idx_timestamp (log_timestamp),
    INDEX idx_level (log_level)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Table for storing query performance metrics (for ML training)
CREATE TABLE IF NOT EXISTS query_performance (
    performance_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    query_hash VARCHAR(64) NOT NULL,
    query_text TEXT NOT NULL,
    execution_time DECIMAL(10, 6) NOT NULL,
    rows_examined BIGINT,
    rows_sent BIGINT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    query_type VARCHAR(20),
    tables_used TEXT,
    using_index BOOLEAN,
    INDEX idx_query_hash (query_hash),
    INDEX idx_execution_time (execution_time),
    INDEX idx_timestamp (timestamp)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Table for tracking index recommendations
CREATE TABLE IF NOT EXISTS index_recommendations (
    recommendation_id INT AUTO_INCREMENT PRIMARY KEY,
    table_name VARCHAR(100) NOT NULL,
    column_names VARCHAR(255) NOT NULL,
    recommendation_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    predicted_improvement DECIMAL(5, 2),
    status ENUM('pending', 'applied', 'rejected', 'testing') DEFAULT 'pending',
    created_by VARCHAR(50),
    applied_date TIMESTAMP NULL,
    actual_improvement DECIMAL(5, 2) NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Insert sample categories
INSERT INTO categories (category_name, parent_category_id, description) VALUES
('Electronics', NULL, 'Electronic devices and accessories'),
('Computers', 1, 'Desktop and laptop computers'),
('Smartphones', 1, 'Mobile phones and tablets'),
('Clothing', NULL, 'Apparel and fashion'),
('Men', 4, 'Men''s clothing'),
('Women', 4, 'Women''s clothing'),
('Books', NULL, 'Books and literature'),
('Home & Garden', NULL, 'Home improvement and gardening');

-- Insert sample products
INSERT INTO products (product_name, category_id, description, price, stock_quantity, supplier) VALUES
('Laptop Pro 15', 2, 'High-performance laptop for professionals', 1299.99, 50, 'Tech Supplier Inc'),
('Smartphone X', 3, 'Latest smartphone with advanced features', 899.99, 100, 'Mobile Wholesale'),
('Wireless Mouse', 2, 'Ergonomic wireless mouse', 29.99, 200, 'Accessories Co'),
('T-Shirt Classic', 5, 'Comfortable cotton t-shirt', 19.99, 500, 'Fashion Depot'),
('Jeans Blue', 5, 'Classic blue jeans', 49.99, 300, 'Fashion Depot'),
('Novel Mystery', 7, 'Bestselling mystery novel', 14.99, 150, 'Book Distributors'),
('Garden Tools Set', 8, 'Complete gardening tools set', 79.99, 80, 'Garden Supply Co');

-- Create a stored procedure for generating test workload
DELIMITER //

CREATE PROCEDURE generate_test_customers(IN num_customers INT)
BEGIN
    DECLARE i INT DEFAULT 0;
    WHILE i < num_customers DO
        INSERT INTO customers (first_name, last_name, email, phone, city, country)
        VALUES (
            CONCAT('FirstName', i),
            CONCAT('LastName', i),
            CONCAT('user', i, '@example.com'),
            CONCAT('+1-555-', LPAD(i, 7, '0')),
            'Sample City',
            'Sample Country'
        );
        SET i = i + 1;
    END WHILE;
END //

DELIMITER ;

-- Grant necessary privileges
GRANT ALL PRIVILEGES ON sadop_db.* TO 'sadop_user'@'%';
GRANT SELECT ON performance_schema.* TO 'sadop_user'@'%';
FLUSH PRIVILEGES;

-- Show created tables
SHOW TABLES;
