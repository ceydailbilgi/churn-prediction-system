-- Schema used by train_model.py --source sql  (SQL Server / T-SQL)
CREATE DATABASE ChurnDB;
GO
USE ChurnDB;
GO

CREATE TABLE customers (
    customer_id    INT PRIMARY KEY,
    tenure_months  INT NOT NULL,
    contract_type  VARCHAR(20) NOT NULL      -- Monthly / OneYear / TwoYear
);

CREATE TABLE subscriptions (
    customer_id      INT PRIMARY KEY REFERENCES customers(customer_id),
    monthly_charges  DECIMAL(8,2) NOT NULL,
    total_charges    DECIMAL(10,2),
    internet_service VARCHAR(10) NOT NULL,   -- DSL / Fiber / No
    tech_support     BIT NOT NULL,
    is_churned       BIT NOT NULL
);

CREATE TABLE support_tickets (
    ticket_id          INT IDENTITY PRIMARY KEY,
    customer_id        INT NOT NULL REFERENCES customers(customer_id),
    resolved_in_hours  DECIMAL(6,2)
);

CREATE INDEX idx_tickets_customer ON support_tickets(customer_id);
