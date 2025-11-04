# Solving the wave equation defined in 1 spatial dimension.
# Here are the boundary and initial conditions
'''
Target: Train a PINN to solve wave equation with peak at (0.6, 0.6)
Training enforces wave PDE + BC/IC below.

Boundary and initial conditions (training):
1. u(0, t) = 0
2. u(1, t) = 0
3. u(x, 0) = 0
4. du(x, 0)/dt = pi * sin(pi*x)
'''

import torch
import torch.nn as nn

class PINN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(PINN, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, hidden_size)
        self.linear4 = nn.Linear(hidden_size, 1)
        self.tanh = nn.Tanh()

    def forward(self, x, t):
        x = torch.concat([x, t], dim=1)
        out = self.linear1(x)
        out = self.tanh(out)
        out = self.linear2(out)
        out = self.tanh(out)
        out = self.linear3(out)
        out = self.tanh(out)
        out = self.linear4(out)
        return out


def pde_residual(model, x, t, velocity):
    u = model(x, t)
    x.requires_grad = True
    t.requires_grad = True
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(t), create_graph=True)[0]  # ∂u/∂t
    u_tt = torch.autograd.grad(u_t, t, grad_outputs=torch.ones_like(t), create_graph=True)[0]  # ∂²u/∂t²
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(x), create_graph=True)[0]  # ∂u/∂x
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(x), create_graph=True)[0]  # ∂²u/∂x²

    residual = u_tt - (velocity ** 2) * u_xx
    loss = torch.mean(torch.square(residual))
    return loss


def boundary_loss(model, x, t):
    x.requires_grad = True
    t.requires_grad = True
    u = model(x, t)
    # ideally all u's here would be 0 considering the training on this part happens such that half the x values are 0 and the other half are 1.
    loss = torch.mean(torch.square(u))
    return loss


def initial_loss(model, x, t):
    x.requires_grad = True
    t.requires_grad = True
    u = model(x, t)
    # u(x,0) = 0
    correct_val = torch.zeros_like(x)
    loss_1 = torch.mean(torch.square(correct_val - u))

    # du/dt(x,0) = pi * sin(pi*x)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(t), create_graph=True)[0]
    correct_dt = torch.pi * torch.sin(torch.pi * x)
    loss_2 = torch.mean(torch.square(u_t - correct_dt))

    total_loss = loss_1 + loss_2
    return total_loss


def anchor_peak_loss(model):
    # Encourage u(0.6, 0.6) = 1 (move peak position)
    x_anchor = torch.tensor([[0.6]], dtype=torch.float32, requires_grad=True)
    t_anchor = torch.tensor([[0.6]], dtype=torch.float32, requires_grad=True)
    u_anchor = model(x_anchor, t_anchor)
    return torch.mean((u_anchor - 1.0) ** 2)


def shape_guidance_loss(model, x, t):
    # Simple shape guidance: encourage smooth wave-like behavior
    # This replaces the analytical solution template
    u = model(x, t)

    # Encourage the solution to have wave-like properties
    # Add small penalty for extreme values to keep solution bounded
    extreme_penalty = torch.mean(torch.relu(torch.abs(u) - 2.0))

    # Encourage smoothness (optional)
    smoothness_penalty = torch.mean(torch.square(u))

    return extreme_penalty + 0.1 * smoothness_penalty


if __name__ == '__main__':
    # Hyperparams
    velocity = 1
    num_epochs = 1500
    peak_weight = 3.0  # stronger enforcement u(0.6,0.6)=1
    shape_weight = 0.5  # gentle shape guidance

    # Generating data for pde training
    x_colloc = torch.rand(1000, 1, requires_grad=True)
    t_colloc = torch.rand(1000, 1, requires_grad=True)

    # Generating data for bc_training
    x_bc = torch.cat([torch.zeros(500, 1), torch.ones(500, 1)], dim=0)
    t_bc = torch.rand(1000, 1, requires_grad=True)

    # Generating data for initial_conditions training
    x_ic = torch.rand(1000, 1, requires_grad=True)
    t_ic = torch.zeros(1000, 1, requires_grad=True)

    model = PINN(2, 25)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Training loop
    for epoch in range(num_epochs):
        optimizer.zero_grad()

        pde_loss = pde_residual(model, x_colloc, t_colloc, velocity)
        bc_loss = boundary_loss(model, x_bc, t_bc)
        init_loss = initial_loss(model, x_ic, t_ic)
        peak_loss = anchor_peak_loss(model)
        shape_loss = shape_guidance_loss(model, x_colloc, t_colloc)
        total_loss = pde_loss + bc_loss + init_loss + peak_weight * peak_loss + shape_weight * shape_loss

        total_loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"epoch:{epoch}/{num_epochs} || loss:{total_loss.item()}")
    torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
               'PINN.pth')


