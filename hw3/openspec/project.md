# Project Context

## Purpose
[Describe your project's purpose and goals]

Example: "A web application for managing task lists with user authentication and collaborative features."

## Tech Stack
- [List your primary technologies]
- Examples:
  - Frontend: React, TypeScript, Tailwind CSS
  - Backend: Node.js, Express, PostgreSQL
  - Testing: Jest, React Testing Library
  - DevOps: Docker, AWS/GCP/Azure

## Project Conventions

### Code Style
[Describe your code style preferences, formatting rules, and naming conventions]

Examples:
- Use ESLint/Prettier for JavaScript/TypeScript
- Follow PEP 8 for Python
- Use camelCase for variables, PascalCase for components/classes
- 2-space indentation
- Maximum line length: 100 characters
- Use descriptive variable and function names

### Architecture Patterns
[Document your architectural decisions and patterns]

Examples:
- MVC/MVP pattern for separation of concerns
- RESTful API design
- Component-based architecture for frontend
- Repository pattern for data access
- Dependency injection for testability

### Testing Strategy
[Explain your testing approach and requirements]

Examples:
- Unit tests for business logic (target: >80% coverage)
- Integration tests for API endpoints
- E2E tests for critical user flows
- All PRs must include tests for new features
- Use test-driven development (TDD) for complex logic

### Git Workflow
[Describe your branching strategy and commit conventions]

Examples:
- Main branch for production-ready code
- Feature branches: `feature/<description>`
- Bug fixes: `fix/<description>`
- Commit messages: Conventional Commits format
  - `feat: add user authentication`
  - `fix: resolve login redirect issue`
  - `docs: update API documentation`

## Domain Context
[Add domain-specific knowledge that AI assistants need to understand]

Examples:
- Key business terms and concepts
- User roles and permissions
- Core workflows and processes
- Domain-specific rules and constraints

## Important Constraints
[List any technical, business, or regulatory constraints]

Examples:
- Must comply with GDPR regulations
- Performance: API responses <200ms
- Browser support: Last 2 versions of Chrome, Firefox, Safari
- No external services without approval
- All user data must be encrypted at rest

## External Dependencies
[Document key external services, APIs, or systems]

Examples:
- Payment processing: Stripe API
- Authentication: Auth0 / Firebase Auth
- Email service: SendGrid
- Database: PostgreSQL hosted on RDS
- CDN: Cloudflare
